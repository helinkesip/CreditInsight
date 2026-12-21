"""V12 analysis of saved V09 models and V11 raw-score SHAP contrasts."""
import hashlib
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from . import systematic_error_shap as v11
from .systematic_error_shap import FOLDS, LABELS, PROB, TARGET, V09, require, sha, save

OUT = v11.HIST / "V12"
METRICS = ["Macro_F1", *[f"Recall_{label}" for label in LABELS]]
DERIVED = {
    "Debt_to_Annual_Income": {"Outstanding_Debt", "Annual_Income"},
    "EMI_to_Salary": {"Total_EMI_per_month", "Monthly_Inhand_Salary"},
    "Investment_to_Salary": {"Amount_invested_monthly", "Monthly_Inhand_Salary"},
    "Total_Accounts": {"Num_Bank_Accounts", "Num_Credit_Card"},
    "Unique_Loan_Types": {"Num_of_Loan"},
}


def load_inputs():
    cache_path = v11.OUT / "shap_margin_contributions.parquet"
    manifest_path = v11.OUT / "shap_cache.json"
    manifest = v11.read_json(manifest_path)
    signature = manifest["Signature"]
    hashes = {}
    ref_path = V09 / "metadata.json"
    oof_path = V09 / "predictions/oof.parquet"
    for path in (ref_path, oof_path):
        v11.checked(path, signature["Inputs"][path.relative_to(v11.ROOT).as_posix()], hashes)
    ref = v11.read_json(ref_path)
    names = ref["Features"]
    require(ref["Run_ID"] == signature["Run_ID"] and ref["Fit_Count"] == 5
            and ref["Params"]["objective"] == "multi:softprob" and ref["Params"]["n_estimators"] == 150
            and names == signature["Features"] and len(set(names)) == 87
            and sum(name.startswith("FE01_") for name in names) == 28, "V09 modeli ve V11 SHAP şeması uyuşmuyor.")
    oof = pd.read_parquet(oof_path).sort_values("Source_Row").reset_index(drop=True)
    require(len(oof) == 70000 and oof.Source_Row.is_unique and oof.Customer_ID.nunique() == 8750
            and oof.Customer_ID.notna().all() and set(oof.Fold) == set(FOLDS) and set(oof.True_Class) == set(LABELS),
            "OOF şeması veya kapsamı farklı.")
    panel = oof.sort_values(["Customer_ID", "Month_Number"]).groupby("Customer_ID", sort=False)
    require(panel.Fold.nunique().eq(1).all() and
            panel.Month_Number.agg(tuple).map(lambda months: months == tuple(range(1, 9))).all(),
            "Müşteriler tek fold ve eksiksiz sekiz ay koşulunu sağlamıyor.")
    matrix, paths = v11.rebuild_oof(ref, oof, hashes)
    require(matrix.index.equals(pd.Index(oof.Source_Row)) and matrix.columns.tolist() == names
            and all(signature["Inputs"].get(key) == digest for key, digest in hashes.items()),
            "OOF girdilerinin kökeni V11 önbelleği ile uyuşmuyor.")
    cached = pd.read_parquet(v11.checked(cache_path, manifest["SHA256"], hashes))
    require(signature["Sample_SHA256"] == hashlib.sha256(
                cached[v11.IDENTITY].to_csv(index=False).encode("utf-8")).hexdigest()
            and cached.Source_Row.is_unique and set(cached.Source_Row).issubset(oof.Source_Row),
            "V11 örneklem üyeliği uyuşmuyor.")
    keys = ["Fold", "Month_Number", "True_Class", "Predicted_Class"]
    pd.testing.assert_frame_equal(cached.set_index("Source_Row")[keys],
                                  oof.set_index("Source_Row").loc[cached.Source_Row, keys])
    customers = pd.Series(pd.factorize(oof.Customer_ID, sort=True)[0] + 1, index=oof.Source_Row)
    np.testing.assert_array_equal(cached.Anonymous_Customer, customers.loc[cached.Source_Row])
    require(cached.columns[-len(names):].tolist() == names and np.isfinite(cached[names].to_numpy()).all(),
            "V11 SHAP katkılarının sırası veya değerleri geçersiz.")
    dictionary_path = V09 / "metrics/feature_dictionary_FE01.csv"
    dictionary = pd.read_csv(dictionary_path)
    hashes[dictionary_path.relative_to(v11.ROOT).as_posix()] = sha(dictionary_path)
    hashes[manifest_path.relative_to(v11.ROOT).as_posix()] = sha(manifest_path)
    require(dictionary.Feature.is_unique and set(dictionary.Feature) == {n for n in names if n.startswith("FE01_")},
            "FE01 kaynak sözlüğü model şemasıyla uyuşmuyor.")
    models = {}
    for fold, path in paths.items():
        model = xgb.Booster(params={"device": "cpu", "nthread": 4})
        model.load_model(path)
        require(model.feature_names == names and model.num_boosted_rounds() == 150, f"{fold} model şeması farklı.")
        models[fold] = model
    return ref, oof, matrix, models, cached, dictionary, hashes


def similarity(matrix, dictionary, threshold, min_pairs):
    require(0 < threshold <= 1 and min_pairs >= 2, "Korelasyon ayarları geçersiz.")
    names = matrix.columns.tolist()
    sources = dictionary.set_index("Feature").Source.to_dict()
    corr = matrix.corr(method="spearman", min_periods=min_pairs)
    valid = matrix.notna().to_numpy(dtype=np.int64)
    counts = valid.T @ valid
    neighbors = {name: set() for name in names}
    rows = []
    for i, j in combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        r = corr.iat[i, j]
        high = bool(np.isfinite(r) and abs(r) >= threshold)
        if high:
            neighbors[a].add(b)
            neighbors[b].add(a)
        relation = ""
        if a == sources.get(b) or b == sources.get(a):
            relation = "Güncel değer ve FE01 özeti"
        elif a in sources and b in sources and sources[a] == sources[b]:
            relation = "Aynı FE01 kaynağı"
        elif a in DERIVED.get(b, set()) or b in DERIVED.get(a, set()):
            relation = "Türetilmiş özellik ve girdi veya ilgili sayaç"
        elif "Unique_Loan_Types" in (a, b) and any(k.startswith("Loan_Type_") for k in (a, b)):
            relation = "Kredi türü sayacı ve tür göstergesi"
        rows.append(dict(Feature_A=a, Feature_B=b, Spearman=r, Abs_Spearman=abs(r), Pairwise_N=int(counts[i, j]),
                         High_Correlation=high, Source_A=sources.get(a, ""), Source_B=sources.get(b, ""), Relation=relation))
    pairs = pd.DataFrame(rows).sort_values("Abs_Spearman", ascending=False, na_position="last")
    groups = {}
    assigned = set()
    for feature in names:
        if feature in assigned or not neighbors[feature]:
            continue
        members = {feature}
        pending = [feature]
        while pending:
            new = neighbors[pending.pop()] - members
            members.update(new)
            pending.extend(new)
        assigned.update(members)
        groups[f"G{len(groups) + 1:02d}"] = [name for name in names if name in members]
    membership = {name: group for group, features in groups.items() for name in features}
    left = pairs.Feature_A.map(membership).fillna("")
    right = pairs.Feature_B.map(membership).fillna("")
    pairs["Correlation_Group"] = left.where(left.eq(right), "")
    return pairs, groups, corr


def gain_and_shap(models, cached, names):
    rows = []
    for fold, model in models.items():
        gain = pd.Series(model.get_score(importance_type="gain"), dtype=float).reindex(names, fill_value=0)
        require(gain.sum() > 0, f"{fold} Gain değerleri eksik.")
        fold_shap = cached.loc[cached.Fold.eq(fold)]
        table = pd.DataFrame({"Fold": fold, "Feature": names, "Gain": gain.to_numpy(),
                              "Gain_Share": (gain / gain.sum()).to_numpy()})
        subsets = {"All": fold_shap, **{c: fold_shap.loc[fold_shap.True_Class.eq(c)] for c in LABELS}}
        for label, subset in subsets.items():
            require(not subset.empty, f"V11 örnekleminde {fold}/{label} grubu boş.")
            absolute = subset[names].abs().mean()
            require(absolute.sum() > 0, f"V11 {fold}/{label} katkıları sıfır.")
            table[f"SHAP_{label}"] = absolute.to_numpy()
            table[f"SHAP_Share_{label}"] = (absolute / absolute.sum()).to_numpy()
            table[f"SHAP_n_{label}"] = len(subset)
        rows.append(table)
    by_fold = pd.concat(rows, ignore_index=True)
    ranked = ["Gain_Share", *[f"SHAP_Share_{label}" for label in ("All", *LABELS)]]
    ranks = [f"{m}_Rank" for m in ranked]
    by_fold[ranks] = by_fold.groupby("Fold")[ranked].rank(ascending=False, method="average").to_numpy()
    metrics = ["Gain", *ranked, *[f"SHAP_{label}" for label in ("All", *LABELS)], *ranks]
    summary = by_fold.groupby("Feature")[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(columns) for columns in summary.columns]
    return by_fold, summary.reset_index()


def scores(y, predicted):
    counts = np.bincount(3 * y + predicted, minlength=9).reshape(3, 3)
    hits = counts.diagonal()
    true = counts.sum(axis=1)
    predicted_n = counts.sum(axis=0)
    return np.r_[(2 * hits / (true + predicted_n)).mean(), hits / true]


def permutation(oof, matrix, models, groups, seed, customers_per_fold, repeats):
    require(customers_per_fold >= 2 and repeats >= 2, "Permütasyon için en az iki müşteri ve iki tekrar gerekir.")
    names = matrix.columns.tolist()
    tests = [("Feature", name, [i]) for i, name in enumerate(names)] + [
        ("Group", group, [names.index(name) for name in members]) for group, members in groups.items()
    ]
    rows, sample_rows = [], []
    print(f"{len(FOLDS) * repeats * len(tests):,} permütasyon tahmini")
    for i, fold in enumerate(FOLDS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        data = oof.loc[oof.Fold.eq(fold)].sort_values(["Customer_ID", "Month_Number"])
        ids = data.Customer_ID.unique()
        chosen = rng.choice(ids, size=min(len(ids), customers_per_fold), replace=False)
        sample = data.loc[data.Customer_ID.isin(chosen)]
        n = len(chosen)
        require(len(sample) == n * 8, f"{fold} örnekleminde eksik müşteri paneli.")
        np.testing.assert_array_equal(sample.Month_Number.to_numpy().reshape(n, 8), np.tile(np.arange(1, 9), (n, 1)))
        y = sample.True_Class.map(TARGET).to_numpy()
        require(set(y) == {0, 1, 2}, f"{fold} örnekleminde üç sınıf yok. Müşteri sayısını artırın.")
        base_x = np.ascontiguousarray(matrix.loc[sample.Source_Row].to_numpy(dtype=np.float32))
        model = models[fold]
        base_p = model.inplace_predict(base_x)
        np.testing.assert_allclose(base_p, sample[PROB], rtol=1e-5, atol=2e-6)
        np.testing.assert_array_equal(base_p.argmax(axis=1), sample.Predicted_Class.map(TARGET))
        base = scores(y, base_p.argmax(axis=1))
        sample_rows.append(dict(Fold=fold, Customers=n, Rows=len(sample),
                                **{f"Actual_{label}": int((y == TARGET[label]).sum()) for label in LABELS},
                                **{f"Baseline_{metric}": score for metric, score in zip(METRICS, base)}))
        original = base_x.reshape(n, 8, len(names))
        work = original.copy()
        flat = work.reshape(base_x.shape)
        for repeat in range(1, repeats + 1):
            order = rng.permutation(n)
            donors = np.empty(n, dtype=int)
            donors[order] = np.roll(order, 1)
            require(np.all(donors != np.arange(n)), f"{fold} kendine eşlenen müşteri bulundu.")
            donated = original[donors]
            for kind, target, columns in tests:
                work[:, :, columns] = donated[:, :, columns]
                perm = scores(y, model.inplace_predict(flat).argmax(axis=1))
                work[:, :, columns] = original[:, :, columns]
                rows.append(dict(Kind=kind, Target=target, Fold=fold, Repeat=repeat,
                                 **{f"Drop_{m}": a - b for m, a, b in zip(METRICS, base, perm)}))
        print(f"{fold} · {n} müşteri, {len(sample):,} ay, {repeats} tekrar tamamlandı", flush=True)
    details = pd.DataFrame(rows)
    delta = [f"Drop_{metric}" for metric in METRICS]
    fold_means = details.groupby(["Kind", "Target", "Fold"], as_index=False)[delta].mean()
    summary = fold_means.groupby(["Kind", "Target"])[delta].agg(["mean", "std", "max"])
    summary.columns = ["_".join(columns) for columns in summary.columns]
    return details, fold_means, summary.reset_index(), pd.DataFrame(sample_rows)

def select_candidates(importance, perm_summary, fold_means, groups, macro_limit, recall_limit):
    require(macro_limit > 0 and recall_limit > 0, "Karar eşikleri pozitif olmalı.")
    limits = pd.Series({"Drop_Macro_F1": macro_limit, **{f"Drop_Recall_{label}": recall_limit for label in LABELS}})
    single = perm_summary.loc[perm_summary.Kind.eq("Feature")].drop(columns="Kind").rename(columns={"Target": "Feature"})
    merged = importance.merge(single, on="Feature", how="left", validate="one_to_one").set_index("Feature")
    require(not merged.filter(regex=r"^Drop_").isna().any().any(), "Özellik bazlı permütasyon metrikleri eksik.")
    means = merged[[f"{m}_mean" for m in limits.index]].set_axis(limits.index, axis=1)
    stds = merged[[f"{m}_std" for m in limits.index]].set_axis(limits.index, axis=1)
    worst = merged[[f"{m}_max" for m in limits.index]].set_axis(limits.index, axis=1)
    single_fold = fold_means.loc[fold_means.Kind.eq("Feature")].set_index("Target")
    positive_folds = single_fold[limits.index].gt(0).groupby(level=0).sum().reindex(merged.index)
    signal = means.ge(limits) & positive_folds.ge(3)
    columns = ["Gain_Share_mean", *[f"SHAP_Share_{s}_mean" for s in ("All", *LABELS)]]
    quantiles = merged[columns].rank(pct=True, method="average")
    class_top = quantiles[[f"SHAP_Share_{s}_mean" for s in LABELS]].ge(0.75)
    class_tail = worst[[f"Drop_Recall_{s}" for s in LABELS]].ge(2 * recall_limit)
    protected = signal.any(axis=1) | class_top.any(axis=1) | class_tail.any(axis=1)
    small = ~protected & means.le(limits).all(axis=1) & worst.le(2 * limits).all(axis=1)
    conservative = small & (means + stds).le(limits).all(axis=1) & quantiles.le(.50).all(axis=1)
    aggressive = small & quantiles.le(.65).all(axis=1)
    ranks = pd.concat([quantiles.max(axis=1), (means / limits).clip(lower=0).max(axis=1)], axis=1).max(axis=1)
    group_table = perm_summary.loc[perm_summary.Kind.eq("Group")].set_index("Target")
    membership, representatives, limited = {}, set(), set()
    for group, members in groups.items():
        membership.update(dict.fromkeys(members, group))
        rep = max(members, key=lambda name: (bool(protected[name]), ranks[name], name))
        representatives.add(rep)
        joint_loss = any(group_table.loc[group, f"{metric}_mean"] >= limit for metric, limit in limits.items())
        cap = max(1, len(members) // 2) if joint_loss else len(members) - 1
        options = sorted((name for name in members if name != rep), key=lambda name: (ranks[name], name))
        # Keep the conservative choice inside the aggressive shortlist.
        options.sort(key=lambda name: not conservative[name])
        conservative.loc[rep] = False
        aggressive.loc[rep] = False
        for name in [n for n in options if conservative[n]][1:]:
            conservative.loc[name] = False
        for name in [n for n in options if aggressive[n]][cap:]:
            aggressive.loc[name] = False
            limited.add(name)
    candidates = pd.DataFrame(index=merged.index)
    candidates["Group"] = candidates.index.map(membership).fillna("")
    candidates["Conservative_Remove"] = conservative & aggressive
    candidates["Aggressive_Remove"] = aggressive
    candidates["Decision"] = np.select(
        [protected | candidates.index.isin(representatives), aggressive], ["Koru", "Çıkarılmaya aday"], default="Belirsiz")
    reasons = []
    for name, row in candidates.iterrows():
        evidence = []
        for label in LABELS:
            if signal.loc[name, f"Drop_Recall_{label}"]:
                evidence.append(f"{label} recall için tekrarlanan kayıp")
            if class_top.loc[name, f"SHAP_Share_{label}_mean"]:
                evidence.append(f"{label} V11 katkısında üst çeyrek")
            if class_tail.loc[name, f"Drop_Recall_{label}"]:
                evidence.append(f"{label} recall bir fold’da belirgin düştü")
        if signal.loc[name, "Drop_Macro_F1"]:
            evidence.append("Macro F1 için tekrarlanan kayıp")
        if name in representatives:
            evidence.append("Korelasyon grubunda korunan temsilci")
        elif row.Aggressive_Remove:
            evidence.append("Düşük Gain ve SHAP sırası, küçük eşleştirilmiş permütasyon kaybı")
        elif name in limited:
            evidence.append("Grup permütasyon kaybı nedeniyle çıkarma sınırı")
        if not evidence:
            evidence.append("Çıkarma eşikleri karşılanmadı")
        reasons.append(" · ".join(evidence))
    candidates["Reason"] = reasons
    return merged.join(candidates).reset_index(), candidates.reset_index()


def write_outputs(pairs, groups, corr, by_fold, details, perm_summary, sample, combined, candidates,
                  ref, cached, hashes, config):
    OUT.mkdir(parents=True, exist_ok=True)
    group_rows = []
    for group, names in groups.items():
        edges = pairs.loc[pairs.Correlation_Group.eq(group) & pairs.High_Correlation]
        group_rows.append(dict(Group=group, Features=" | ".join(names), Size=len(names),
                               Threshold_Edges=len(edges), Possible_Edges=len(names) * (len(names) - 1) // 2))
    definitions = pd.DataFrame(group_rows, columns=["Group", "Features", "Size", "Threshold_Edges", "Possible_Edges"])
    group_metrics = perm_summary.loc[perm_summary.Kind.eq("Group")].drop(columns="Kind").rename(columns={"Target": "Group"})
    definitions = definitions.merge(group_metrics, on="Group", how="left", validate="one_to_one")
    views = {
        "feature_similarity.csv": pairs, "correlation_groups.csv": definitions,
        "feature_importance_combined.csv": combined, "importance_by_fold.csv": by_fold,
        "permutation_fold_repetitions.csv": details, "permutation_sample.csv": sample,
        "feature_selection_candidates.csv": candidates,
    }
    for filename, table in views.items():
        save(OUT / filename, table)
    strategies = {}
    for label in ("Conservative", "Aggressive"):
        skippable = set(candidates.loc[candidates[f"{label}_Remove"], "Feature"])
        strategies[label] = dict(Removed=[name for name in ref["Features"] if name in skippable],
                                 Retained=[name for name in ref["Features"] if name not in skippable])
    save(OUT / "V13_exploratory_feature_strategies.json", strategies)
    save(OUT / "metadata.json", dict(V09_Run_ID=ref["Run_ID"], Features=ref["Features"], SHAP_Rows=len(cached),
         SHAP_Customers=int(cached.Anonymous_Customer.nunique()), Config=config, Sources_SHA256=hashes))
    report = write_report(pairs, definitions, combined, cached, sample, strategies, config)
    figures(corr, groups, combined, definitions)
    return report


def figures(corr, groups, table, definitions):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    names = [name for members in groups.values() for name in members]
    ordered = names + [name for name in corr if name not in names]
    grid = corr.loc[ordered, ordered]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(grid, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(title="OOF özellikleri · Spearman sıra korelasyonu", xlabel="Özellik sırası", ylabel="Özellik sırası")
    for end in np.cumsum(definitions.Size):
        ax.axhline(end - .5, color="#232a30", linewidth=.45)
        ax.axvline(end - .5, color="#232a30", linewidth=.45)
    fig.colorbar(im, ax=ax, label="Spearman r")
    finish(fig, "01_spearman.png")

    top = table.nlargest(15, "Drop_Macro_F1_mean").iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.Feature, top.Drop_Macro_F1_mean, xerr=top.Drop_Macro_F1_std, color="#256b89", capsize=3)
    ax.axvline(0, color="#43484e", linewidth=.7)
    ax.set(title="Müşteri blok permütasyonu · en yüksek Macro F1 kayıpları",
           xlabel="Ortalama skor kaybı ± fold örnek standart sapması")
    finish(fig, "02_permutation_macro_f1.png")

    mean_cols = [f"Drop_{m}_mean" for m in METRICS]
    individual = table.set_index("Feature").nlargest(12, "Drop_Macro_F1_mean")[mean_cols]
    grid = pd.concat([individual, definitions.set_index("Group")[mean_cols]]).astype(float)
    bound = max(1e-6, float(np.abs(grid.to_numpy()).max()))
    fig, ax = plt.subplots(figsize=(8, max(5, len(grid) * .33)))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(4), ["Macro F1", "Poor recall", "Standard recall", "Good recall"], rotation=15)
    ax.set_yticks(range(len(grid)), grid.index)
    ax.set_title("Seçili özellik ve korelasyon gruplarında model skor kaybı")
    fig.colorbar(im, ax=ax, label="Fold ortalaması · başlangıç − permütasyon")
    finish(fig, "03_class_recall.png")


def write_report(pairs, groups, combined, cached, sample, strategies, config):
    high = pairs.loc[pairs.High_Correlation]
    highlights = []
    for label, edges in high.loc[high.Relation.ne("")].groupby("Relation", sort=False):
        example = edges.iloc[0]
        highlights.append(f"- {label} · {len(edges)} çift. {example.Feature_A} ve {example.Feature_B} (r={example.Spearman:.3f}).")
    relation_text = "\n".join(highlights) or "Eşiği geçen çiftlerin arasında işaretlenen kaynak ilişkisi bulunmadı."
    top_gain = combined.nlargest(3, "Gain_Share_mean").Feature.str.cat(sep=", ")
    top_shap = combined.nlargest(3, "SHAP_Share_All_mean").Feature.str.cat(sep=", ")
    class_signals = []
    for label in LABELS:
        best = combined.nlargest(1, f"Drop_Recall_{label}_mean").iloc[0]
        class_signals.append(f"- {label} · {best.Feature} (recall kaybı {best[f'Drop_Recall_{label}_mean']:+.4f} "
                             f"± {best[f'Drop_Recall_{label}_std']:.4f}).")
    lines = []
    for name, label in (("Conservative", "Muhafazakâr"), ("Aggressive", "Daha agresif")):
        removed = strategies[name]["Removed"]
        preview = ", ".join(removed[:10]) or "aday çıkmadı"
        lines.append(f"- **{label}** · {len(removed)} çıkarma adayı, {len(strategies[name]['Retained'])} özellik. {preview}.")
    text = f"""# V12 · Özellik tekrarı ve model katkısı

V09 multiclass FE01 OOF matrislerinde 87 özellik için {len(pairs):,} Spearman çifti incelendi. |r| ≥ {config['correlation']:.2f} eşiğini {len(high)} çift karşıladı ve {len(groups)} bağlantılı bileşen bulundu. Hesap eşleşen dolu satırlara dayanır. Bir grupta tüm çiftlerin aynı eşiği aşması gerekmez. Korelasyon ortak hareketi gösterir; çıkarma kararı için diğer ölçümler de kullanıldı.

{relation_text}

## Gain, SHAP ve permütasyon

En yüksek ortalama fold Gain payı {top_gain} özelliklerinde. V11 örnekleminde mutlak ham skor kontrast katkısı en yüksek üç özellik {top_shap}. SHAP analizi {len(cached):,} kayıt ve {cached.Anonymous_Customer.nunique():,} müşteriyi kapsar. Kayıtlar hata yönü, kohort ve fold’a göre seçildiği için bu değerler OOF popülasyonuna genellenemez. Sınıf tabloları gerçek etikete göre iki sınıfın SHAP farkının mutlak değerini özetler. Doğru tahminlerde gerçek sınıf ile ikinci aday, hatalarda tahmin ile gerçek sınıf karşılaştırılır. Birleşik tablo fold ortalamasını, örnek standart sapmasını ve Gain/SHAP sıralarının fold değişkenliğini içerir.

Permütasyonda {int(sample.Customers.sum()):,} müşteri ve {int(sample.Rows.sum()):,} ay kullanıldı. Aynı fold içinde bir müşterinin sekiz aylık seçili değerleri, takvim ayı hizası korunarak başka müşterinin dizisiyle değiştirildi. Gruptaki sütunlar birlikte taşındı. Fold başına {config['repeats']} tekrar önce kendi içinde ortalandı. Pozitif değer skor kaybıdır. Diğer sütunlarla finansal ilişkiler bozulabilir. Permütasyon, yeniden eğitimde aynı özelliğin çıkarılmasının performans etkisini ölçmez.

Her sınıfta ortalama recall kaybı en yüksek özellik aşağıdadır.

{chr(10).join(class_signals)}

## V13 adayları

{chr(10).join(lines)}

Muhafazakâr strateji, Gain ve tüm SHAP sıralarında alt yarıyı ve Macro F1/recall fold ortalaması + bir örnek standart sapmasının karar eşikleri içinde kalmasını arar. Daha agresif strateji alt %65’i kullanır ve hem ortalama hem tek fold kaybını sınırlar. Eşikler Macro F1 için {config['macro_limit']:.3f}, her sınıfın recall değeri için {config['recall_limit']:.3f}. Sınıfa özgü katkı veya kayıp işareti bulunan özellikler ve korelasyon gruplarının temsilcileri korunur. Bu eşikler keşifsel karar kurallarıdır.

V13’te her dış fold için özellik seçimi yalnızca o fold’un eğitim bölümüyle yapılmalı. Permütasyon temelli seçim için dış eğitim içinde müşteri bazlı iç CV kullanılmalı. V12 OOF aday listelerinin amacı V13 stratejilerini tasarlamaktır. Dış validation yalnızca son model karşılaştırmasında kullanılmalı.
"""
    save(OUT / "V12_Feature_Redundancy_Raporu.md", text)
    return text
