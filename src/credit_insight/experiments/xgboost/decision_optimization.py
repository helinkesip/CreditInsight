"""V17 nested decision-rule selection with frozen V16-T017 outer probabilities."""
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from . import hyperparameter_optimization as v16
from . import nested_feature_selection as v13
from . import systematic_error_shap as v11
from .nested_feature_selection import commit, complete, fingerprint, row_digest
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, require, save, sha
from ._layout import source_key, source_sha

V16 = v11.HIST / "V16"
OUT = v11.HIST / "V17"
SCENARIOS = ("S00", "S01", "S02")
MULTIPLIERS = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65)


def reference(context):
    ref, _, _, _, folds, _, _, _, hashes = context
    selected_file = V16 / "selected/hyperparameters.json"
    meta_file = V16 / "metadata.json"
    scores_file = V16 / "trials.csv"
    selected = v11.read_json(selected_file)
    meta = v11.read_json(meta_file)
    fixed = v11.read_json(v16.FIXED / "S04/feature_names.json")
    features, params = selected["Features"], selected["Params"]
    require(selected["Trial"] == meta["Selected_Trial"] == 17 and selected["Same_As_Reference"] is False
            and meta["Reference"] == "V13-S04" and meta["OOF_Rows"] == 70000 and meta["Fold_Count"] == len(FOLDS)
            and features == meta["Features"] == fixed["Features"] and len(set(features)) == fixed["Count"] == 39
            and features == [name for name in ref["Features"] if name in features],
            "Referans V16-T017 ve kayıtlı 39 özellik sırası uyuşmuyor.")
    trials = pd.read_csv(scores_file)
    candidate = trials.loc[trials.Trial.eq(17) & trials.State.eq("COMPLETE")]
    require(len(candidate) == 1 and all(candidate.iloc[0][name] == params[name] for name in v16.SPACE)
            and params == {**ref["Params"], **{name: params[name] for name in v16.SPACE}},
            "Kayıtlı T017 hiperparametreleri arama kaydıyla uyuşmuyor.")
    key = candidate.Cache_Key.iat[0]
    require(key == fingerprint([meta["Run_Key"], {name: params[name] for name in v16.SPACE}]),
            "T017 deneme önbelleği anahtarı uyuşmuyor.")
    for file, digest in hashes.items():
        if file.startswith(("data/", "outputs/CreditScore_Preprocessing/")) or file.endswith((
                "credit_score_features.py", "credit_score_imputation.py", "temporal_credit_features.py",
                "09_XGBoost_Updated_Preprocessing.ipynb")):
            require(meta["Sources_SHA256"].get(file) == digest, f"T017 preprocessing kaynağı farklı: {file}")
    archives = {}
    for fold in FOLDS:
        directory = V16 / "fold_cache" / key
        paths = v16.fold_paths(directory, fold)
        marker = directory / f"{fold}_complete.json"
        part = folds[fold]
        fold_key = fingerprint([key, fold, row_digest(part["train"]), row_digest(part["val"])])
        require(complete(marker, fold_key, paths) and v11.read_json(marker)["Features"] == features,
                f"T017/{fold} kayıtlı fold checkpoint'i doğrulanamadı.")
        model = V16 / "selected/models" / f"{fold}.json"
        require(sha(model) == selected["Model_SHA256"][fold] == sha(paths["model"]),
                f"T017/{fold} seçilen model ile fold checkpoint'i farklı.")
        archives[fold] = paths["predictions"]
        hashes[source_key(marker)] = source_sha(marker)
    for path in (selected_file, meta_file, scores_file, Path(__file__)):
        hashes[source_key(path)] = source_sha(path)
    return selected, archives, hashes


def fit_inner(outer, inner, train, val, pipeline, rebuild, canonical, features, params, months, key):
    folder = OUT / "inner_cache" / outer / inner
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"predictions": folder / "probabilities.parquet", "audit": folder / "fit_audit.json"}
    marker = folder / "complete.json"
    if complete(marker, key, paths):
        print(f"{outer}/{inner} · uyumlu iç OOF olasılıkları kullanıldı", flush=True)
        result = pd.read_parquet(paths["predictions"])
    else:
        print(f"{outer}/{inner} · T017 iç eğitim", flush=True)
        pipe = clone(pipeline).fit_cleaned(train)
        policy = pipe.outliers_.metadata()
        require(policy["Policy"] == pipeline.outliers_.metadata()["Policy"]
                and policy["Fit_Source_SHA256"] == row_digest(train.Source_Row),
                f"{outer}/{inner} preprocessing fit kapsamı yanlış.")
        train_x, _ = v13.encode_panel(pipe, train, rebuild, canonical)
        val_x, _ = v13.encode_panel(pipe, val, rebuild, canonical)
        require(train_x.columns.equals(val_x.columns), f"{outer}/{inner} iç girdi sütunları farklı.")
        # Feature slots absent after an inner fit are constant on both sides, as in V13's nested fits.
        x = train_x.reindex(columns=features, fill_value=0)
        v = val_x.reindex(columns=features, fill_value=0)
        y = train.Credit_Score.map(TARGET).to_numpy()
        weight, counts, normalized = v13.w09(y)
        model = xgb.XGBClassifier(**params)
        tick = perf_counter()
        model.fit(x, y, sample_weight=weight, verbose=False)
        elapsed = perf_counter() - tick
        model_info = model.get_booster()
        require(model_info.feature_names == features and model_info.num_boosted_rounds() == params["n_estimators"]
                and np.array_equal(model.classes_, v13.CODES), "İç T017 model şeması farklı.")
        result = v13.frame_predictions(val, inner, model.predict_proba(v), months)
        result = result.rename(columns={"Fold": "Inner_Fold"}).assign(Fold=outer)
        save(paths["predictions"], result)
        save(paths["audit"], dict(Fit_Source_SHA256=row_digest(train.Source_Row), Val_Source_SHA256=row_digest(val.Source_Row),
                                  Features=features, Zero_Filled=[name for name in features if name not in train_x],
                                  Outlier_Policy=policy, Train_Seconds=elapsed, W09_Counts=counts.tolist(),
                                  W09_Class_Weights=normalized.tolist(), Customers_Exposed=len(train.Customer_ID.unique())))
        commit(marker, key, paths)
    expected = val[["Source_Row", "Customer_ID"]].assign(
        Month_Number=val.Month.map(months), True_Class=val.Credit_Score, Fold=outer, Inner_Fold=inner)
    pd.testing.assert_frame_equal(result[expected.columns], expected, check_dtype=False)
    p = checked_probabilities(result)
    np.testing.assert_array_equal(p.argmax(axis=1), result.Predicted_Class.map(TARGET))
    return result


def checked_probabilities(frame):
    p = frame[PROB].to_numpy(dtype=float)
    require(p.shape == (len(frame), 3) and np.isfinite(p).all() and (p >= 0).all()
            and np.allclose(p.sum(axis=1), 1, atol=1e-6), "OOF olasılıkları geçersiz.")
    return p


def rule_predictions(p, scenario, coefficients=()):
    if scenario == "S00":
        return p.argmax(axis=1)
    if scenario == "S01":
        return (p * np.asarray(coefficients)).argmax(axis=1)
    if scenario == "S02":
        eligible = p >= np.asarray(coefficients)
        preferred = np.where(eligible, p, -np.inf).argmax(axis=1)
        return np.where(eligible.any(axis=1), preferred, p.argmax(axis=1))
    raise ValueError(f"Bilinmeyen karar senaryosu: {scenario}")


def macro_f1(y, predicted):
    matrix = np.bincount(3 * y + predicted, minlength=9).reshape(3, 3)
    support = matrix.sum(axis=1) + matrix.sum(axis=0)
    per_class = np.divide(2 * matrix.diagonal(), support, out=np.zeros(3), where=support != 0)
    return float(per_class.mean())


def optimize_rules(oof):
    p = checked_probabilities(oof)
    y = oof.True_Class.map(TARGET).to_numpy()
    base = rule_predictions(p, "S00")
    choices = {
        "S01": ((poor, 1.0, good) for poor, good in product(MULTIPLIERS, repeat=2)),
        "S02": product(THRESHOLDS, repeat=3),
    }
    rules = {"S00": dict(Coefficients=[], Inner_OOF_Macro_F1=macro_f1(y, base), Candidates=1, Changed_Rows=0)}
    for scenario, values in choices.items():
        best = None
        n = 0
        neutral = 1.0 if scenario == "S01" else 0.45
        for coefficients in values:
            pred = rule_predictions(p, scenario, coefficients)
            score = macro_f1(y, pred)
            changed = int((pred != base).sum())
            # On a tie prefer fewer changed decisions, then the grid point closest to neutral.
            priority = (-round(score, 12), changed, round(sum(abs(v - neutral) for v in coefficients), 12), coefficients)
            if best is None or priority < best[0]:
                best = (priority, score, changed, coefficients)
            n += 1
        _, score, changed, coefficients = best
        rules[scenario] = dict(Coefficients=list(coefficients), Inner_OOF_Macro_F1=score, Candidates=n, Changed_Rows=changed)
    return rules


def learn_fold(outer, split, context, selected, inner_run_key, seed):
    ref, _, clean, months, _, fold_pipeline, rebuild, _, _ = context
    canonical, features, params = ref["Features"], selected["Features"], selected["Params"]
    panel = clean.loc[split["train"]].reset_index(drop=True)
    require(set(panel.Customer_ID).isdisjoint(clean.loc[split["val"], "Customer_ID"]),
            f"{outer} dış validation müşterisi iç eğitim kapsamına girdi.")
    pipeline_hash = ref["Pipeline_SHA256"][outer]
    fold_key = fingerprint([inner_run_key, outer, row_digest(panel.Source_Row), pipeline_hash])
    key = fingerprint([fold_key, MULTIPLIERS, THRESHOLDS])
    folder = OUT / "decision_parameters"
    folder.mkdir(parents=True, exist_ok=True)
    files = {"rules": folder / f"{outer}.json"}
    marker = folder / f"{outer}_complete.json"
    if complete(marker, key, files):
        print(f"{outer} · doğrulanmış karar parametreleri kullanıldı", flush=True)
        return v11.read_json(files["rules"])
    v11.checked(v11.CV_DIR / outer / "preprocessing_pipeline.joblib", pipeline_hash, {})
    pipeline, _ = fold_pipeline(outer)
    split_inner = StratifiedGroupKFold(n_splits=len(FOLDS), shuffle=True, random_state=seed)
    chunks = []
    for inner, (fit, eval_) in zip(FOLDS, split_inner.split(panel, panel.Credit_Score, panel.Customer_ID), strict=True):
        train, val = (panel.iloc[ix].reset_index(drop=True) for ix in (fit, eval_))
        require(set(train.Customer_ID).isdisjoint(val.Customer_ID) and set(train.Credit_Score) == set(LABELS)
                and set(val.Credit_Score) == set(LABELS), f"{outer}/{inner} iç grup veya sınıf kapsamı farklı.")
        inner_key = fingerprint([fold_key, inner, row_digest(train.Source_Row), row_digest(val.Source_Row)])
        chunks.append(fit_inner(outer, inner, train, val, pipeline, rebuild, canonical, features, params, months, inner_key))
    oof = pd.concat(chunks, ignore_index=True).sort_values(["Customer_ID", "Month_Number"])
    groups = oof.groupby("Customer_ID", sort=False)
    require(oof.Source_Row.is_unique and len(oof) == len(panel) and set(oof.Source_Row) == set(panel.Source_Row)
            and groups.Inner_Fold.nunique().eq(1).all()
            and groups.Month_Number.agg(tuple).map(lambda values: values == tuple(range(1, 9))).all(),
            f"{outer} iç OOF, dış eğitimi müşteri-ay düzeyinde tam bir kez kapsamıyor.")
    rules = optimize_rules(oof)
    result = dict(Fold=outer, Classes=LABELS, Inner_OOF_Rows=len(oof), Inner_Customers=oof.Customer_ID.nunique(),
                  Fit_Source_SHA256=row_digest(panel.Source_Row), Seed=seed, Rules=rules)
    save(files["rules"], result)
    commit(marker, key, files)
    return result


def run(seed=42):
    context = v13.load_context()
    selected, archives, hashes = reference(context)
    inner_run_key = fingerprint(dict(Protocol="V17-T017-decisions-v1", Seed=seed, Params=selected["Params"],
                                     Features=selected["Features"], XGBoost=xgb.__version__, Sklearn=sklearn_version,
                                     NumPy=np.__version__, Pandas=pd.__version__, Sources=hashes))
    rules = {fold: learn_fold(fold, split, context, selected, inner_run_key, seed) for fold, split in context[4].items()}
    return evaluate(context, selected, archives, hashes, inner_run_key, seed, rules)

def classification(table):
    y = table.True_Class.map(TARGET).to_numpy()
    predicted = table.Predicted_Class.map(TARGET).to_numpy()
    p, r, f, support = precision_recall_fscore_support(y, predicted, labels=v13.CODES, zero_division=0)
    matrix = np.bincount(3 * y + predicted, minlength=9).reshape(3, 3)
    summary = dict(Rows=len(y), Accuracy=float((y == predicted).mean()), Macro_F1=macro_f1(y, predicted))
    by_class = pd.DataFrame(dict(Class=LABELS, Precision=p, Recall=r, F1=f, Support=support,
                                 Predicted=matrix.sum(axis=0), Predicted_Share=matrix.sum(axis=0) / len(y)))
    confusion = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    confusion = confusion.rename_axis(index="True_Class", columns="Predicted_Class").stack().rename("Count").reset_index()
    confusion["Share_Within_True_Class"] = confusion.Count / confusion.groupby("True_Class").Count.transform("sum")
    return summary, by_class, confusion


def validate_outer(context, archives, legacy):
    path = V16 / "selected/oof.parquet"
    base = pd.read_parquet(path).sort_values("Source_Row").reset_index(drop=True)
    legacy = legacy.sort_values("Source_Row").reset_index(drop=True)
    require(len(base) == 70000 and base.Source_Row.is_unique and base.Trial.eq(17).all(),
            "T017 dış OOF kapsamı veya trial kimliği farklı.")
    pd.testing.assert_frame_equal(base[v13.KEYS], legacy[v13.KEYS], check_dtype=False)
    for fold in FOLDS:
        archived = pd.read_parquet(archives[fold])
        columns = v13.KEYS + ["Predicted_Class", *PROB]
        expected = base.loc[base.Fold.eq(fold), columns].set_index("Source_Row").sort_index()
        actual = archived[columns].set_index("Source_Row").sort_index()
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        require(set(expected.index) == set(context[4][fold]["val"]), f"{fold} T017 dış OOF fold üyeliği değişmiş.")
    np.testing.assert_array_equal(checked_probabilities(base).argmax(axis=1), base.Predicted_Class.map(TARGET))
    base["Anonymous_Customer"] = legacy.Anonymous_Customer.to_numpy()
    scores_path = V16 / "top3_comparison.csv"
    registered = pd.read_csv(scores_path).query("Trial == 17")
    score, _, _ = classification(base)
    require(len(registered) == 1, "V16 T017 kayıtlı skoru yok.")
    for metric in ("Macro_F1", "Accuracy"):
        np.testing.assert_allclose(score[metric], registered[f"OOF_{metric}"].iat[0], rtol=0, atol=1e-10)
    return base, {p.relative_to(ROOT).as_posix(): sha(p) for p in (path, scores_path)}


def evaluate(context, selected, archives, hashes, run_key, seed, rules):
    _, legacy, customers, cohort_hashes = v11.read_reference()
    baseline, baseline_hashes = validate_outer(context, archives, legacy)
    fold_metrics, class_metrics, confusion_rows, overall, cohorts, transitions, corrections, parameters = ([] for _ in range(8))
    p = checked_probabilities(baseline)
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        predicted = np.full(len(baseline), -1, dtype=int)
        for fold, fold_data in rules.items():
            rule = fold_data["Rules"][scenario]
            rows = baseline.Fold.eq(fold).to_numpy()
            predicted[rows] = rule_predictions(p[rows], scenario, rule["Coefficients"])
            parameters.append(dict(Fold=fold, Scenario=scenario, Inner_OOF_Rows=fold_data["Inner_OOF_Rows"],
                                   Inner_Customers=fold_data["Inner_Customers"], Inner_OOF_Macro_F1=rule["Inner_OOF_Macro_F1"],
                                   Candidates=rule["Candidates"], Inner_Changed_Rows=rule["Changed_Rows"],
                                   **dict(zip(LABELS, rule["Coefficients"] or [None] * 3))))
        require(np.isin(predicted, v13.CODES).all(), f"{scenario} bazı satırlara sınıf atanmadı.")
        modified = baseline.assign(Predicted_Class=np.asarray(LABELS)[predicted])
        paired, timeline = v13.compare_predictions(baseline, modified, customers, scenario)
        for fold, block in [("OOF", paired), *paired.groupby("Fold", sort=True)]:
            scores, by_class, confusion = classification(block)
            scores = dict(Scenario=scenario, Fold=fold, **scores, Fixed=int(block.Fixed.sum()),
                          Regressed=int(block.Regressed.sum()))
            target = overall if fold == "OOF" else fold_metrics
            target.append(scores)
            class_metrics.append(by_class.assign(Scenario=scenario, Fold=fold))
            confusion_rows.append(confusion.assign(Scenario=scenario, Fold=fold))
        pair_counts = paired.groupby(["Fold", "True_Class"], as_index=False).agg(
            Rows=("Source_Row", "size"), Fixed=("Fixed", "sum"), Regressed=("Regressed", "sum"))
        corrections.append(pair_counts.assign(Scenario=scenario, Net=pair_counts.Fixed - pair_counts.Regressed))
        systematic = paired.loc[paired.Cohort.ne(v11.GROUPS[2])]
        require(systematic.Anonymous_Customer.nunique() == 729 and len(systematic) == 5832, "Sistematik kohort kapsamı farklı.")
        for cohort, data in [("Sistematik · tümü", systematic), *systematic.groupby("Label_Stability")]:
            scores, _, _ = classification(data)
            cohorts.append(dict(Scenario=scenario, Cohort=cohort, Customers=data.Anonymous_Customer.nunique(),
                                Fixed=int(data.Fixed.sum()), Regressed=int(data.Regressed.sum()), **scores))
        require(len(timeline) == 61250, "Aylık müşteri geçiş kapsamı farklı.")
        for name, group in [("Gerçek geçiş", timeline.loc[timeline.Transition]), *timeline.groupby("Direction")]:
            transitions.append(dict(Scenario=scenario, Direction=name, Rows=len(group), Accuracy=group.Correct.mean(),
                                    Error_Rate=1 - group.Correct.mean(), Exact_Transitions=int(group.Exact_Transition.sum()),
                                    Exact_Transition_Rate=group.Exact_Transition.mean() if group.Transition.all() else np.nan,
                                    Predicted_Transitions=int(group.Predicted_Transition.sum()),
                                    Fixed=int(group.Fixed.sum()), Regressed=int(group.Regressed.sum())))
        columns = v13.KEYS + ["Scenario", "Predicted_Class", "V09_Predicted_Class", *PROB, "Anonymous_Customer",
                              "Cohort", "Label_Stability", "Fixed", "Regressed"]
        # The Probability_* columns remain the original T017 outputs for every rule.
        save(prediction_dir / f"{scenario}_oof.parquet", paired[columns].rename(
            columns={"V09_Predicted_Class": "T017_Argmax_Class"}))
    by_fold = pd.DataFrame(fold_metrics)
    base_fold = by_fold.loc[by_fold.Scenario.eq("S00")].set_index("Fold")
    for metric in ("Macro_F1", "Accuracy"):
        by_fold[f"Delta_{metric}_vs_S00"] = by_fold[metric] - by_fold.Fold.map(base_fold[metric])
    measures = ["Macro_F1", "Accuracy", "Delta_Macro_F1_vs_S00", "Delta_Accuracy_vs_S00"]
    summary = by_fold.groupby("Scenario")[measures].agg(["mean", "std"])
    summary.columns = ["_".join(key) for key in summary.columns]
    oof = pd.DataFrame(overall)
    for metric in ("Macro_F1", "Accuracy"):
        oof[f"Delta_{metric}_vs_S00"] = oof[metric] - oof.loc[oof.Scenario.eq("S00"), metric].iat[0]
    matrices = pd.concat(confusion_rows, ignore_index=True)
    classes = pd.concat(class_metrics, ignore_index=True)
    cohorts = pd.DataFrame(cohorts)
    temporal = pd.DataFrame(transitions)
    tables = {"fold_metrics": by_fold, "fold_summary": summary.reset_index(), "oof_metrics": oof,
              "class_metrics_and_prediction_distribution": classes, "confusion_matrices": matrices,
              "paired_corrections": pd.concat(corrections, ignore_index=True), "systematic_customer_metrics": cohorts,
              "temporal_transition_metrics": temporal, "fold_decision_parameters": pd.DataFrame(parameters)}
    for name, table in tables.items():
        save(OUT / f"{name}.csv", table)
    save(OUT / "metadata.json", dict(Run_Key=run_key, Reference="V16-T017", Trial=17, Seed=seed, Features=selected["Features"],
         Params=selected["Params"], Class_Order=LABELS, Weighting="W09", Outer_Model_Fits=0, Inner_Folds=5,
         OOF_Rows=70000, Probability_Source="V16-T017 unchanged", S01_Multiplier_Grid=MULTIPLIERS,
         S02_Threshold_Grid=THRESHOLDS, Sources_SHA256={**hashes, **cohort_hashes, **baseline_hashes}))
    report = write_report(oof, cohorts, temporal)
    figures(by_fold, matrices, classes)
    return tables, report


def write_report(oof, cohorts, temporal):
    lines = []
    for row in oof.itertuples():
        systemic = cohorts.loc[cohorts.Scenario.eq(row.Scenario) & cohorts.Cohort.eq("Sistematik · tümü")].iloc[0]
        transition = temporal.loc[temporal.Scenario.eq(row.Scenario) & temporal.Direction.eq("Gerçek geçiş")].iloc[0]
        lines.append(f"- **{row.Scenario}** · OOF Macro F1 {row.Macro_F1:.6f} ({row.Delta_Macro_F1_vs_S00:+.6f}), "
                     f"Accuracy {row.Accuracy:.6f}, {row.Fixed} düzelen ve {row.Regressed} bozulan kayıt. "
                     f"Sistematik kohort doğruluğu %{100 * systemic.Accuracy:.2f}; gerçek geçiş ayı doğruluğu "
                     f"%{100 * transition.Accuracy:.2f}.")
    best = oof.sort_values(["Macro_F1", "Scenario"], ascending=[False, True]).iloc[0].Scenario
    text = f"""# V17 · XGBoost karar optimizasyonu

S00, V16-T017 argmax kararıdır. S01 ve S02 parametreleri her dış fold’un eğitim bölümünde müşteri bazlı iç OOF Macro F1 üzerinden öğrenildi. Dış kararlar kayıtlı T017 olasılıklarına uygulandı. OOF dosyalarındaki olasılıklar T017’nin özgün çıktılarıdır. Çarpılmış karar skorları olasılık olarak raporlanmadı.

{chr(10).join(lines)}

Birleşik OOF Macro F1 en yüksek senaryoda **{best}**. Eşleştirilmiş fold farklarına ve sınıf metriklerine de bakılmalı. 729 müşterinin kohortu yalnız değerlendirmede kullanıldı. Tam geçiş, önceki ve mevcut gerçek sınıfların ikisinin de doğru tahmin edilmesini gerektirir. Önceki model ve özellik seçimleri aynı CV verisine dayandığı için sonuçlar keşifsel CV bulgularıdır.
"""
    save(OUT / "V17_Decision_Optimization_Raporu.md", text)
    return text


def figures(fold, confusion, classes):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for scenario, subset in fold.groupby("Scenario"):
        ax.plot(subset.Fold, subset.Delta_Macro_F1_vs_S00, marker="o", label=scenario)
    ax.axhline(0, color="#444444", linewidth=.7)
    ax.set(title="T017 argmax’a göre fold Macro F1 farkı", ylabel="Eşleştirilmiş fark")
    ax.legend()
    finish(fig, "01_fold_macro_f1.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for scenario, ax in zip(SCENARIOS, axes, strict=True):
        table = confusion.loc[confusion.Scenario.eq(scenario) & confusion.Fold.eq("OOF")]
        grid = table.pivot(index="True_Class", columns="Predicted_Class",
                           values="Share_Within_True_Class").loc[LABELS, LABELS]
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(3), LABELS, rotation=20)
        ax.set_yticks(range(3), LABELS)
        ax.set(title=scenario, xlabel="Tahmin")
        for i, j in product(range(3), repeat=2):
            value = grid.iat[i, j]
            ax.text(j, i, f"{value:.1%}", ha="center", va="center", color="white" if value > .6 else "black")
    axes[0].set_ylabel("Gerçek sınıf")
    fig.colorbar(im, ax=axes, shrink=.78)
    fig.savefig(folder / "02_oof_confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    data = classes.loc[classes.Fold.eq("OOF")].pivot(index="Scenario", columns="Class",
                                                     values="Predicted_Share").loc[:, LABELS]
    ax = data.plot.bar(rot=0, figsize=(7, 4), color=["#ad542b", "#256b89", "#5c8756"])
    ax.set(title="Birleşik OOF tahmin sınıflarının dağılımı", ylabel="Tahmin payı", xlabel="")
    finish(ax.figure, "03_predicted_class_share.png")
