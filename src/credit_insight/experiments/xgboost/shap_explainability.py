"""V22 TreeSHAP on the frozen V18 holdout predictions and 39-feature matrix."""
from importlib.metadata import version
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from packaging.version import Version
from scipy.special import softmax

from . import holdout_test_evaluation as v21
from . import validation_evaluation as v20
from .nested_feature_selection import commit, complete, fingerprint
from .systematic_error_shap import HIST, LABELS, PROB, ROOT, require, save, sha

OUT = HIST / "V22"
V21_PRED = v21.OUT / "holdout_predictions.parquet"
V21_META = v21.OUT / "holdout_metadata.json"
RATIOS = {"Debt_to_Annual_Income", "EMI_to_Salary", "Investment_to_Salary", "Credit_Utilization_Ratio",
          "Balance_to_Salary", "Delayed_Payment_per_Loan"}
CUSTOMER_GROUPS = ("8 ay doğru", "8 ay yanlış", "Değişken etiket", "Sabit etiket")


def inputs(shap):
    config, meta, _, files = v21.references()
    previous = v20.read_json(V21_META)
    require(previous["Model"] == "V18" and previous["Model_Fit_Rows"] == 70000
            and previous["Features"] == config["Features"] and len(set(config["Features"])) == 39
            and previous["Thresholds"] == config["Thresholds"] == v20.THRESHOLDS
            and previous["Decision"] == "V18 S02" and previous["Pairwise_Overlapping_Customers"] == 0
            and previous["Pairwise_Overlapping_Source_Rows"] == 0
            and previous["Model_SHA256"] == files["final_model.json"]
            and previous["Preprocessing_SHA256"] == files["preprocessing_pipeline.joblib"]
            and previous["Inference_Config_SHA256"] == files["inference_config.json"],
            "V21 holdout kayıtları dondurulmuş V18 paketiyle uyuşmuyor.")
    split = next(item for item in previous["Splits"] if item["Split"] == "holdout")
    require(split["Rows"] == 15000 and split["Customers"] == 1875, "V21 holdout kapsamı farklı.")
    indices = v21.INDICES / "holdout_indices.npy"
    hashes = {file.relative_to(ROOT).as_posix(): sha(file) for file in
              (v21.HOLDOUT, indices, V21_PRED, V21_META, v20.BUNDLE / "manifest.json")}
    for file in (v21.HOLDOUT, indices):
        name = file.relative_to(ROOT).as_posix()
        require(hashes[name] == previous["Sources_SHA256"][name], f"V21 holdout kaynağı değişmiş: {file.name}")
    packages = {package: version(package) for package in ("numpy", "pandas", "matplotlib", "scipy", "xgboost", "shap", "joblib")}
    settings = dict(Algorithm="shap.TreeExplainer", Model_Output="raw", Feature_Perturbation="tree_path_dependent",
                    Approximate=False, Axes=["row", "feature", "class"], Features=config["Features"], Classes=LABELS,
                    Thresholds=config["Thresholds"], Package_Versions=packages, SHAP_Version=shap.__version__,
                    Sources_SHA256=hashes)
    return config, meta, indices, settings


def holdout_matrix(config, meta, indices):
    panel = pd.read_parquet(v21.HOLDOUT)
    saved = pd.read_parquet(V21_PRED)
    require(len(panel) == len(saved) == 15000 and panel.Source_Row.is_unique and saved.Source_Row.is_unique
            and set(panel.Source_Row) == set(saved.Source_Row) == set(np.load(indices, allow_pickle=False))
            and panel.Customer_ID.notna().all() and panel.Customer_ID.nunique() == 1875
            and panel.groupby("Customer_ID").size().eq(8).all(),
            "Açıklama paneli V21 kayıtlı holdout satırlarıyla uyuşmuyor.")
    panel = panel.set_index("Source_Row", drop=False).loc[saved.Source_Row].reset_index(drop=True)
    keys = ["Source_Row", "Customer_ID", "Month", "True_Class"]
    expected = panel[["Source_Row", "Customer_ID", "Month", "Credit_Score"]].rename(columns={"Credit_Score": "True_Class"})
    pd.testing.assert_frame_equal(saved[keys], expected, check_dtype=False)
    runtime = v20.BUNDLE / "runtime"
    spec = importlib.util.spec_from_file_location("v22_archived_inference", runtime / "final_model_inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(runtime))
    try:
        spec.loader.exec_module(module)
        bundle = module.load_bundle(v20.BUNDLE)
        require(bundle.metadata == config and bundle.preprocessor.outliers_.metadata() == meta["Outlier_Policy"]
                and bundle.preprocessor.outliers_.metadata()["Fit_Source_SHA256"] == meta["Training_Row_SHA256"],
                "Yüklenen preprocessing V18 fit kaydıyla uyuşmuyor.")
        x = module.build_features(bundle.preprocessor, panel[config["Required_Clean_Input"]], config["Features"])
        np.testing.assert_array_equal(x.index, saved.Source_Row)
        require(x.columns.tolist() == config["Features"] and x.shape == (15000, 39), "V18 girdi şeması farklı.")
        booster = bundle.model.get_booster()
    finally:
        sys.path.remove(str(runtime))
    return x, booster, saved, module.threshold_classes


def compute_shap(shap, config, meta, indices, batch_size):
    tick = perf_counter()
    x, booster, saved, threshold_classes = holdout_matrix(config, meta, indices)
    names = config["Features"]
    feature_values = x.to_numpy(dtype=np.float32, copy=True)
    booster.set_param({"nthread": config["Params"]["n_jobs"]})
    tree = shap.TreeExplainer(booster, model_output="raw", feature_perturbation="tree_path_dependent")
    start = perf_counter()
    values = np.empty((len(x), len(names), len(LABELS)), dtype=np.float32)
    base = np.empty((len(x), len(LABELS)), dtype=np.float32)
    margins = np.empty_like(base)
    for lo in range(0, len(x), batch_size):
        sl = slice(lo, min(lo + batch_size, len(x)))
        matrix = xgb.DMatrix(feature_values[sl], feature_names=names, nthread=config["Params"]["n_jobs"])
        chunk = tree.shap_values(matrix, approximate=False, check_additivity=False)
        if isinstance(chunk, list):
            chunk = np.stack(chunk, axis=-1)
        bias = np.asarray(tree.expected_value)
        raw = booster.predict(matrix, output_margin=True, strict_shape=True)
        require(chunk.shape == (len(raw), len(names), len(LABELS)) and raw.shape == (len(chunk), len(LABELS))
                and bias.shape == (len(LABELS),), "SHAP satır, özellik veya sınıf ekseni farklı.")
        values[sl], base[sl], margins[sl] = chunk, bias, raw
    elapsed = perf_counter() - start
    require(np.isfinite(values).all() and np.isfinite(base).all() and np.isfinite(margins).all(),
            "SHAP katkıları, baz değerler veya marjlar sonlu değil.")
    reconstructed = base.astype(float) + values.sum(axis=1, dtype=float)
    np.testing.assert_allclose(reconstructed, margins, atol=3e-4, rtol=2e-5)
    p = saved[PROB].to_numpy()
    np.testing.assert_allclose(softmax(margins.astype(float), axis=1), p, atol=2e-6, rtol=1e-5)
    cuts = [config["Thresholds"][label] for label in LABELS]
    np.testing.assert_array_equal(np.asarray(LABELS)[threshold_classes(p, cuts)], saved.Predicted_Class)
    anon = pd.factorize(saved.Customer_ID, sort=True)[0]
    row_ids = np.arange(len(x), dtype=np.int32)
    records = pd.DataFrame(dict(Row_Index=row_ids, Record_Ref=[f"V22-R{i + 1:05}" for i in row_ids],
                                Customer_Ref=[f"V22-C{a + 1:04}" for a in anon], Month=saved.Month,
                                Month_Number=saved.Month.map(config["Month_Order"]), True_Class=saved.True_Class,
                                S02_Class=saved.Predicted_Class, Argmax_Class=np.asarray(LABELS)[p.argmax(axis=1)]))
    require(records.Month_Number.notna().all() and records.groupby("Customer_Ref").Month_Number.nunique().eq(8).all(),
            "Anonim kayıt eşleştirmesinde ay kapsamı farklı.")
    records[PROB] = saved[PROB]
    records["S02_Confidence"] = p[np.arange(len(records)), records.S02_Class.map(v20.TARGET)]
    timing = dict(SHAP_Seconds=elapsed, Preparation_And_SHAP_Seconds=perf_counter() - tick,
                  Max_Additivity_Error=float(np.abs(reconstructed - margins).max()))
    return dict(shap_values=values, base_values=base, raw_margins=margins, feature_values=feature_values), records, timing


def cached(shap, config, meta, indices, settings, batch_size):
    folder = OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    files = {"arrays": folder / "holdout_shap.npz", "records": folder / "anonymous_records.parquet"}
    marker = folder / "cache_manifest.json"
    key = fingerprint(["V22-v1", settings])
    if complete(marker, key, files):
        with np.load(files["arrays"], allow_pickle=False) as data:
            arrays = {name: data[name] for name in ("shap_values", "base_values", "raw_margins", "feature_values")}
        records = pd.read_parquet(files["records"])
        require(arrays["shap_values"].shape == (15000, 39, 3) and len(records) == 15000,
                "SHAP önbelleğinin eksenleri farklı.")
        np.testing.assert_array_equal(records.Row_Index, np.arange(15000))
        return arrays, records, v20.read_json(marker)["Timing"], True
    arrays, records, timing = compute_shap(shap, config, meta, indices, batch_size)
    tmp = files["arrays"].with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(files["arrays"])
    save(files["records"], records)
    commit(marker, key, files, Timing=timing)
    return arrays, records, timing, False


def importance(values, names):
    absolute = np.abs(values).mean(axis=0, dtype=float)
    table = pd.DataFrame(absolute, index=names, columns=LABELS).rename_axis("Feature")
    table["Overall"] = table[LABELS].mean(axis=1)
    table = table.sort_values("Overall", ascending=False, kind="stable").reset_index()
    table.insert(0, "Rank", np.arange(1, len(table) + 1))
    table["Feature_Group"] = [
        "FE01" if name.startswith("FE01_") else "Finansal oran" if name in RATIOS else "Ham / taban"
        for name in table.Feature
    ]
    groups = table.groupby("Feature_Group", as_index=False)[["Overall", *LABELS]].sum()
    return table, groups

def customer_groups(records, values, names):
    profiles = records.assign(Correct=records.True_Class.eq(records.S02_Class)).groupby("Customer_Ref").agg(
        Correct=("Correct", "sum"), Months=("Row_Index", "size"), True_Classes=("True_Class", "nunique"))
    require(profiles.Months.eq(8).all() and len(profiles) == 1875, "Müşteri grupları sekiz aylık holdout’a uymuyor.")
    definitions = {
        CUSTOMER_GROUPS[0]: profiles.Correct.eq(8), CUSTOMER_GROUPS[1]: profiles.Correct.eq(0),
        CUSTOMER_GROUPS[2]: profiles.True_Classes.gt(1), CUSTOMER_GROUPS[3]: profiles.True_Classes.eq(1),
    }
    per_group, counts, examples = [], [], {}
    for group, condition in definitions.items():
        ids = profiles.index[condition]
        block = records.Customer_Ref.isin(ids).to_numpy()
        counts.append(dict(Group=group, Customers=len(ids), Rows=int(block.sum())))
        if len(ids):
            abs_shap = np.abs(values[block]).mean(axis=0, dtype=float)
            frame = pd.DataFrame(abs_shap, columns=LABELS).assign(Feature=names)
            frame["Overall"] = frame[LABELS].mean(axis=1)
            per_group.append(frame.assign(Group=group, Customers=len(ids), Rows=int(block.sum())))
            # Deterministic distinct customers where the groups allow distinct selections.
            eligible = [customer for customer in ids if customer not in examples.values()]
            examples[group] = eligible[0] if eligible else ids[0]
    return pd.concat(per_group, ignore_index=True), pd.DataFrame(counts), examples


def local_examples(records, arrays, names):
    choices, contribution_tables = [], []
    used = set()
    correct = records.True_Class.eq(records.S02_Class)
    available = []

    def choose(mask, category, n=1, descending=True):
        pool = records.loc[mask & ~records.Row_Index.isin(used)].sort_values(
            ["S02_Confidence", "Row_Index"], ascending=[not descending, True])
        chosen = pool.head(n)
        available.append(dict(Category=category, Candidates=int(mask.sum()), Selected=len(chosen)))
        for row in chosen.itertuples(index=False):
            i = row.Row_Index
            used.add(i)
            code = LABELS.index(row.S02_Class)
            direction = arrays["shap_values"][i, :, code]
            item = records.iloc[i].to_dict()
            item.update(Category=category, Explained_Class=row.S02_Class,
                        Base_Value=float(arrays["base_values"][i, code]), Raw_Margin=float(arrays["raw_margins"][i, code]))
            choices.append(item)
            rank = np.argsort(-np.abs(direction), kind="stable")
            contribution_tables.append(pd.DataFrame(dict(Record_Ref=row.Record_Ref, Customer_Ref=row.Customer_Ref,
                Category=category, Explained_Class=row.S02_Class, Feature=np.asarray(names)[rank],
                Feature_Value=arrays["feature_values"][i, rank], SHAP_Contribution=direction[rank],
                Direction=np.select([direction[rank] > 0, direction[rank] < 0], ["Artırır", "Azaltır"], default="Sıfır"))))

    for label in LABELS:
        choose(correct & records.True_Class.eq(label), f"Doğru · {label}")
    for actual in LABELS:
        for predicted in LABELS:
            if actual != predicted:
                choose(records.True_Class.eq(actual) & records.S02_Class.eq(predicted), f"Hata · {actual} → {predicted}")
    choose(~correct, "Yüksek güvenli hata", n=2)
    choose(records.Row_Index.notna(), "Düşük güvenli tahmin", n=2, descending=False)
    return pd.DataFrame(choices), pd.concat(contribution_tables, ignore_index=True), pd.DataFrame(available)


def global_figures(shap, arrays, table, groups, names, plots, seed):
    values, x, base = (arrays[key] for key in ("shap_values", "feature_values", "base_values"))
    sample = np.sort(np.random.default_rng(seed).choice(len(x), min(2500, len(x)), replace=False))

    def bar(data, series, title, filename):
        ranked = data.nlargest(20, series).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(ranked.Feature, ranked[series], color="#256b89")
        ax.set(title=title, xlabel="Ortalama |SHAP| · ham marj")
        finish(fig, plots / filename)

    bar(table, "Overall", "V18 · ilk 20 global özellik", "01_global_top20.png")
    for code, label in enumerate(LABELS):
        bar(table, label, f"{label} · ilk 20 özellik", f"02_importance_{label}.png")
        explanation = shap.Explanation(values=values[sample, :, code], base_values=base[sample, code],
                                       data=x[sample], feature_names=names)
        ax = shap.plots.beeswarm(explanation, max_display=15, show=False)
        fig = ax.figure if ax is not None else plt.gcf()
        fig.axes[0].set_title(f"{label} · sınıf marjında SHAP beeswarm")
        finish(fig, plots / f"03_beeswarm_{label}.png")
    top = table.head(15).set_index("Feature").iloc[::-1]
    ax = top[LABELS].plot.barh(figsize=(9, 7), color=["#ad542b", "#256b89", "#548b66"])
    ax.set(title="Sınıf bazlı SHAP önem karşılaştırması", xlabel="Ortalama |SHAP| · ham marj", ylabel="")
    finish(ax.figure, plots / "04_class_comparison.png")
    ax = groups.set_index("Feature_Group")[LABELS].plot.bar(rot=15, figsize=(8, 4),
                                                           color=["#ad542b", "#256b89", "#548b66"])
    ax.set(title="Özellik ailelerinin toplam önemi", ylabel="Özellik ortalama |SHAP| toplamı", xlabel="")
    finish(ax.figure, plots / "05_feature_group_totals.png")
    fig, axes = plt.subplots(5, 3, figsize=(14, 16), squeeze=False)
    for feature, row in zip(table.Feature.head(5), axes, strict=True):
        j = names.index(feature)
        valid = sample[np.isfinite(x[sample, j])]
        for code, (label, ax) in enumerate(zip(LABELS, row, strict=True)):
            ax.scatter(x[valid, j], values[valid, j, code], s=7, alpha=.3, color="#256b89")
            ax.axhline(0, color="#333333", linewidth=.6)
            ax.set_title(f"{label} · {feature}", fontsize=9)
            ax.set(xlabel="Model girdi değeri", ylabel="SHAP")
    finish(fig, plots / "06_dependence_top5_by_class.png")
    return len(sample)


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def local_figures(shap, local, arrays, names, folder):
    for row in local.itertuples(index=False):
        i, k = row.Row_Index, LABELS.index(row.Explained_Class)
        explanation = shap.Explanation(values=arrays["shap_values"][i, :, k], base_values=arrays["base_values"][i, k],
                                       data=arrays["feature_values"][i], feature_names=names)
        plt.figure()
        shap.plots.waterfall(explanation, max_display=10, show=False)
        fig = plt.gcf()
        fig.suptitle(f"{row.Record_Ref} · {row.Customer_Ref} · {row.Month}\n"
                     f"Gerçek {row.True_Class} · S02 {row.S02_Class} · açıklanan marj {row.Explained_Class}", y=1.02)
        finish(fig, folder / f"{row.Record_Ref}.png")


def customer_figures(records, arrays, names, group_table, table, examples, folder):
    top = table.Feature.head(10).tolist()
    view = group_table.pivot(index="Feature", columns="Group", values="Overall").reindex(top[::-1])
    ax = view.plot.barh(figsize=(10, 6))
    ax.set(title="Müşteri gruplarının SHAP önemi", xlabel="Ortalama |SHAP| · üç sınıf ortalaması", ylabel="")
    finish(ax.figure, folder / "01_customer_group_importance.png")
    histories = []
    for group, customer in examples.items():
        subset = records.loc[records.Customer_Ref.eq(customer)].sort_values("Month_Number")
        rows = subset.Row_Index.to_numpy()
        months = subset.Month_Number
        # A fixed margin class makes monthly SHAP values directly comparable.
        label = subset.S02_Class.iloc[-1]
        k = LABELS.index(label)
        values = arrays["shap_values"][rows, :, k]
        ranked = np.argsort(-np.abs(values).mean(axis=0), kind="stable")[:5]
        for j in ranked:
            histories.append(subset.assign(Group=group, Explained_Class=label, Feature=names[j], SHAP_Contribution=values[:, j],
                                           Class_Raw_Margin=arrays["raw_margins"][rows, k],
                                           Class_Base_Value=arrays["base_values"][rows, k]))
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(months, subset.True_Class.map(v20.TARGET), "o-", label="Gerçek")
        axes[0].plot(months, subset.S02_Class.map(v20.TARGET), "s--", label="S02 kararı")
        axes[0].set_yticks(range(3), LABELS)
        axes[0].legend(loc="upper left")
        for c in LABELS:
            axes[1].plot(months, subset[f"Probability_{c}"], marker="o", label=c)
        axes[1].set_ylabel("Özgün olasılık")
        axes[1].legend(loc="upper left")
        for j in ranked:
            axes[2].plot(months, values[:, j], marker="o", label=names[j])
        axes[2].set(ylabel=f"{label} marjında SHAP", xlabel="Ay")
        axes[2].legend(fontsize=8, loc="best")
        axes[2].set_xticks(range(1, 9))
        fig.suptitle(f"{customer} · {group}")
        finish(fig, folder / f"02_monthly_{CUSTOMER_GROUPS.index(group) + 1}_{customer}.png")
    return pd.concat(histories, ignore_index=True)

def write_report(table, groups, group_counts, cases, timing, reused, plot_rows):
    leading = ", ".join(table.Feature.head(5))
    by_class = "\n".join(f"- **{label}** · {', '.join(table.nlargest(3, label).Feature)}" for label in LABELS)
    counts = "\n".join(f"- {row.Group} · {row.Customers} müşteri ve {row.Rows} kayıt."
                       for row in group_counts.itertuples(index=False))
    buckets = ", ".join(f"{row.Feature_Group} {row.Overall:.4f}" for row in groups.itertuples(index=False))
    unavailable = cases.loc[cases.Selected.eq(0), "Category"]
    coverage = f" Örnek bulunmayan gruplar {', '.join(unavailable)}." if len(unavailable) else ""
    text = f"""# V22 · V18 XGBoost SHAP açıklamaları

V21’de değerlendirilmiş 15.000 holdout kaydının tamamı, kayıtlı V18 modeli ve 39 sıralı özellik ile açıklandı. TreeExplainer, Poor, Standard ve Good sınıflarının **ham model marjlarını** açıkladı. Baz değer ile 39 katkının toplamı ilgili marjı verdi. En büyük mutlak toplamsallık farkı {timing['Max_Additivity_Error']:.3g}. Özgün olasılıklar marjların softmax dönüşümüyle ve V21 tahminleriyle karşılaştırıldı. S02 sınıfı ayrı kaydedildi. SHAP katkıları eşik kuralını veya olasılık puanı değişimini doğrudan açıklamaz.

## Global önem

Üç sınıf eşit ağırlıklı ele alındığında en yüksek ortalama mutlak katkıya sahip beş özellik {leading}. Sınıf başına ilk üç özellik aşağıdadır.

{by_class}

Özellik ailesi başına toplam ortalama mutlak katkı {buckets}. Ailelerin özellik sayıları farklıdır. Ham/taban grubu güncel finansal ve kodlanmış girdileri de içerir. Beeswarm ve dependence görselleri için {plot_rows} sabit tohumlu kayıt kullanıldı. Tabloların hesapları 15.000 kaydı kapsar.

## Yerel örnekler ve müşteri geçmişi

Güven, S02’nin seçtiği sınıfın özgün olasılığıdır. Waterfall grafikleri bu sınıfın ham marjını ve ona katkı veren özellikleri gösterir.{coverage} Müşteri grupları örtüşebilir. Aylık grafiklerde her müşteri için son ayın tahmin sınıfının marjı sekiz ay boyunca karşılaştırıldı.

{counts}

TreeSHAP hesaplama süresi {timing['SHAP_Seconds']:.2f} saniye. Bu çalıştırmada önbellek kullanımı {'evet' if reused else 'hayır'}.

Bu açıklamalar model katkılarıdır. Nedensel yorum, gerçek finansal etki tahmini veya kredi onay kararı olarak kullanılmamalıdır. Holdout sonuçları model ya da eşik seçiminde kullanılmadı.
"""
    save(OUT / "V22_SHAP_Explainability_Raporu.md", text)
    return text


def run(batch_size=1024, seed=42):
    try:
        import shap
    except ModuleNotFoundError as error:
        if error.name != "shap":
            raise
        raise ModuleNotFoundError('Notebook ortamına python -m pip install "shap>=0.52" komutuyla SHAP kurun.') from error
    require(Version(shap.__version__) >= Version("0.52"), "V18 vektör baz skoru için SHAP 0.52 veya üstü gerekli.")
    require(1 <= batch_size <= 15000, "SHAP batch boyutu geçersiz.")
    config, meta, indices, settings = inputs(shap)
    arrays, records, timing, reused = cached(shap, config, meta, indices, settings, batch_size)
    names = config["Features"]
    table, groups = importance(arrays["shap_values"], names)
    by_class = table.melt(id_vars=["Feature", "Feature_Group"], value_vars=LABELS,
                          var_name="Class", value_name="Mean_Absolute_SHAP").sort_values(
        ["Class", "Mean_Absolute_SHAP", "Feature"], ascending=[True, False, True])
    by_class["Rank"] = by_class.groupby("Class").cumcount() + 1
    local, contributions, coverage = local_examples(records, arrays, names)
    group_table, counts, examples = customer_groups(records, arrays["shap_values"], names)
    reports = OUT / "tables"
    local_dir = OUT / "local"
    customer_dir = OUT / "customers"
    fig_root = OUT / "figures"
    charts = [fig_root / name for name in ("global", "local", "customers")]
    for folder in (reports, local_dir, customer_dir, *charts):
        folder.mkdir(parents=True, exist_ok=True)
    save(OUT / "data" / "feature_names.json", names)
    save(OUT / "data" / "class_mapping.json", dict(Class_Order=LABELS, Class_Mapping=v20.TARGET))
    save(OUT / "shap_configuration.json", dict(**settings, Timing=timing, Cache_Reused=reused,
         Count=15000, Plot_Sampling_Seed=seed, Batch_Size_On_Cache_Miss=batch_size,
         Anonymous_Link="Row_Index maps zero-based indices in NPZ to anonymous_records.parquet"))
    for name, frame in {
        "global_importance.csv": table, "class_importance.csv": by_class, "feature_group_importance.csv": groups,
    }.items():
        save(reports / name, frame)
    save(local_dir / "examples.csv", local)
    save(local_dir / "feature_contributions.parquet", contributions)
    save(local_dir / "example_coverage.csv", coverage)
    save(customer_dir / "group_counts.csv", counts)
    save(customer_dir / "group_feature_importance.csv", group_table)
    save(customer_dir / "representative_customers.json", examples)
    plot_rows = global_figures(shap, arrays, table, groups, names, charts[0], seed)
    local_figures(shap, local, arrays, names, charts[1])
    histories = customer_figures(records, arrays, names, group_table, table, examples, charts[2])
    save(customer_dir / "monthly_contributions.parquet", histories)
    text = write_report(table, groups, counts, coverage, timing, reused, plot_rows)
    save(OUT / "DATA_LAYOUT.md", """# V22 açıklama verisi

data/holdout_shap.npz, yalnız sayısal diziler içerir. shap_values dizisinin sırası satır, özellik, sınıftır.
base_values ve raw_margins satır, sınıf; feature_values satır, özellik biçimindedir.
data/anonymous_records.parquet dosyasındaki sıfır bazlı Row_Index dizilerle birleştirme anahtarıdır.
Özellik ve sınıf eksenlerinin sırası data/feature_names.json ve data/class_mapping.json dosyalarındadır.
Customer_Ref ve Record_Ref yalnızca bu çıktıya ait anonim anahtarlardır.
Özgün olasılıklar ve S02 kararı kayıt tablosunda ayrı sütunlardadır.
local/feature_contributions.parquet seçilen sınıf marjının işaretli 39 katkısını içerir.
customers/monthly_contributions.parquet seçilen müşterilerin aylık katkılarını içerir.
Diziler allow_pickle=False ile açılabilir. Bu dosyaları okumak için notebook çalıştırmak gerekmez.
""")
    return table, counts, local, text
