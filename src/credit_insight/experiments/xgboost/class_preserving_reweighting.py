"""V15: redistribute V14 difficulty weights within each W09 class."""
import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import __version__ as sklearn_version

from . import hard_example_reweighting as v14
from . import nested_feature_selection as v13
from . import systematic_error_shap as v11
from .nested_feature_selection import commit, complete, fingerprint, row_digest
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, require, save, sha
from ._layout import MODULE_DIR, source_key, source_sha

V13 = v14.V13
V14 = v14.OUT
OUT = v11.HIST / "V15"
MULTIPLIERS = v14.MULTIPLIERS
WEIGHT_COLUMNS = ["Source_Row", "Customer_ID", "True_Class", "Hard", "Wrong_Months", "Inner_Fold", "W09"]
SCORES = ["Macro_F1", "Accuracy", "Log_Loss"]


def verify_reference(context, baseline, previous):
    ref, _, _, _, folds, _, _, _, hashes = context
    references = v14.reference_setup(baseline, ref, folds)
    require(previous["Reference"] == "V13-S03" and previous["Reference_Run_Key"] == baseline["Run_Key"]
            and previous["XGBoost_Params"] == ref["Params"]
            and previous["Multipliers"] == MULTIPLIERS
            and previous["Hard_Min_Wrong_Months"] == v14.MIN_WRONG_MONTHS,
            "V14 arşivi V13-S03, W09 zorluk protokolü veya model ayarlarıyla uyuşmuyor.")
    for fold, record in references.items():
        require(previous["Features"][fold] == record["Keep"], f"{fold} V14 ve V13-S03 özellikleri farklı.")
    for path, digest in hashes.items():
        if path.startswith(("data/", "outputs/CreditScore_Preprocessing/")) or path.endswith((
                "credit_score_features.py", "credit_score_imputation.py", "temporal_credit_features.py",
                "09_XGBoost_Updated_Preprocessing.ipynb")):
            require(baseline["Sources_SHA256"].get(path) == previous["Sources_SHA256"].get(path) == digest,
                    f"V13–V15 preprocessing kökeni farklı: {path}")
    return references


def archived_weights(fold, train, reference):
    directory = V14 / "difficulty_cache" / fold
    marker_path = directory / "complete.json"
    marker = v11.read_json(marker_path)
    artifacts = {"customers": directory / "customer_difficulty.parquet", "provenance": directory / "inner_sources.csv"}
    require(complete(marker_path, marker["Key"], artifacts), f"{fold} V14 zorluk önbelleği doğrulanamadı.")
    hard = pd.read_parquet(artifacts["customers"])
    expected_rows = train[["Source_Row", "Customer_ID"]].assign(True_Class=train.Credit_Score).reset_index(drop=True)
    expected_customers = train.groupby("Customer_ID").size()
    require(hard.Customer_ID.is_unique and set(hard.Customer_ID) == set(expected_customers.index)
            and expected_customers.eq(8).all() and hard.Months.eq(8).all()
            and hard.Hard.notna().all() and hard.Wrong_Months.between(0, 8).all(),
            f"{fold} kayıtlı zorluk tablosu yalnız dış eğitim müşterilerini kapsamıyor.")
    path = V14 / "weights" / f"{fold}_training_weights.parquet"
    stored = pd.read_parquet(path, columns=[*WEIGHT_COLUMNS, "Fold"])
    require(stored.Fold.eq(fold).all() and stored.Source_Row.is_unique and set(stored.Source_Row) == set(train.Source_Row),
            f"{fold} V14 satır ağırlığı dış eğitim kapsamıyla uyuşmuyor.")
    stored = stored.set_index("Source_Row", drop=False).loc[train.Source_Row].reset_index(drop=True)
    pd.testing.assert_frame_equal(stored[expected_rows.columns], expected_rows, check_dtype=False)
    flags = ["Hard", "Wrong_Months", "Inner_Fold"]
    registered = hard.set_index("Customer_ID").loc[stored.Customer_ID, flags].reset_index(drop=True)
    pd.testing.assert_frame_equal(stored[flags], registered, check_dtype=False)
    expected, counts, normalized = v13.w09(stored.True_Class.map(TARGET).to_numpy())
    checkpoint = v11.read_json(reference["Paths"]["weights"])
    require(checkpoint["Classes"] == LABELS, f"{fold} V13 sınıf sırası farklı.")
    np.testing.assert_array_equal(counts, checkpoint["Counts"])
    np.testing.assert_allclose(normalized, checkpoint["Weights"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(stored.W09, expected, rtol=0, atol=1e-12)
    paths = (marker_path, artifacts["customers"], artifacts["provenance"], path)
    return stored[WEIGHT_COLUMNS].copy(), {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def class_preserving_weights(fold, stored):
    table = stored.copy()
    by_class = table.True_Class
    base = table.W09.to_numpy(dtype=float)
    hard = table.Hard.to_numpy(dtype=bool)
    require(np.isfinite(base).all() and (base > 0).all() and set(by_class) == set(LABELS),
            f"{fold} arşiv W09 değerleri veya sınıfları geçersiz.")
    base_totals = table.groupby("True_Class").W09.sum().reindex(LABELS)
    audit = []
    for scenario, multiplier in MULTIPLIERS.items():
        raw = pd.Series(base * np.where(hard, multiplier, 1.0), index=table.index)
        raw_totals = raw.groupby(by_class).sum().reindex(LABELS)
        factors = base_totals / raw_totals
        table[scenario] = raw * by_class.map(factors)
        final_totals = table.groupby("True_Class")[scenario].sum().reindex(LABELS)
        np.testing.assert_allclose(final_totals, base_totals, rtol=0, atol=1e-8,
                                   err_msg=f"{fold}/{scenario} W09 sınıf ağırlığı toplamı korunmadı")
        np.testing.assert_allclose(table[scenario].mean(), 1, rtol=0, atol=1e-12)
        if scenario == "S00":
            np.testing.assert_array_equal(table[scenario], table.W09)
        for label in LABELS:
            class_rows = by_class.eq(label).to_numpy()
            hard_rows = class_rows & hard
            audit.append(dict(Fold=fold, Scenario=scenario, True_Class=label, Multiplier=multiplier,
                              Rows=int(class_rows.sum()), Hard_Rows=int(hard_rows.sum()),
                              W09_Total=base_totals[label], Raw_Total=raw_totals[label],
                              Normalization_Factor=factors[label], Final_Total=final_totals[label],
                              Total_Difference=final_totals[label] - base_totals[label],
                              Hard_W09_Total=base[hard_rows].sum(),
                              Hard_Final_Total=table.loc[hard_rows, scenario].sum(),
                              Final_Mean_Weight=table[scenario].mean()))
    return table, pd.DataFrame(audit)


def output_paths(scenario, fold):
    return {name: OUT / path for name, path in {
        "model": f"models/{scenario}/{fold}.json", "metrics": f"metrics/{scenario}_{fold}.csv",
        "classes": f"metrics/{scenario}_{fold}_classes.csv", "predictions": f"predictions/{scenario}/{fold}.parquet",
        "log": f"training_logs/{scenario}_{fold}.csv",
    }.items()}


def fit_outer(scenario, fold, features, params, matrices, weights, months, key):
    paths = output_paths(scenario, fold)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    (xt, train, yt), (xv, val, yv) = matrices["train"], matrices["val"]
    np.testing.assert_array_equal(train.Source_Row, weights.Source_Row)
    np.testing.assert_array_equal(train.Credit_Score, weights.True_Class)
    x_train, x_val = xt[features], xv[features]
    model = xgb.XGBClassifier(**params)
    print(f"{scenario}/{fold} · {len(features)} özellik · zor müşteri {MULTIPLIERS[scenario]:g}x", flush=True)
    start = perf_counter()
    model.fit(x_train, yt, sample_weight=weights[scenario].to_numpy(),
              eval_set=[(x_train, yt), (x_val, yv)], verbose=50)
    elapsed = perf_counter() - start
    booster = model.get_booster()
    require(booster.feature_names == features and booster.num_boosted_rounds() == params["n_estimators"]
            and np.array_equal(model.classes_, v13.CODES), "V15 modelinin özellik sırası, sınıfları veya turu farklı.")
    log = model.evals_result()
    learning = [log[f"validation_{i}"]["mlogloss"] for i in range(2)]
    require(all(len(row) == params["n_estimators"] for row in learning), "V15 öğrenme logu eksik.")
    v13.write_model(paths["model"], model)
    rows, classes = [], []
    for i, (split, x, panel, y) in enumerate((("train", x_train, train, yt), ("val", x_val, val, yv))):
        probability = model.predict_proba(x)
        metrics, per_class = v13.score_predictions(y, probability)
        np.testing.assert_allclose(metrics["Log_Loss"], learning[i][-1], atol=2e-6, rtol=1e-6,
                                   err_msg=f"{scenario}/{fold}/{split}: ağırlıksız log loss")
        rows.append(dict(Scenario=scenario, Fold=fold, Split=split, Features=len(features), Train_Seconds=elapsed, **metrics))
        classes.append(per_class.assign(Scenario=scenario, Fold=fold, Split=split))
        if split == "val":
            save(paths["predictions"], v13.frame_predictions(panel, fold, probability, months).assign(Scenario=scenario))
    save(paths["metrics"], pd.DataFrame(rows))
    save(paths["classes"], pd.concat(classes, ignore_index=True))
    save(paths["log"], pd.DataFrame(dict(Round=range(1, params["n_estimators"] + 1),
                                        Train_Log_Loss=learning[0], Validation_Log_Loss=learning[1])))
    commit(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, paths, Features=features)


def run():
    context = v13.load_context()
    ref, _, clean, months, folds, fold_pipeline, rebuild, _, hashes = context
    m13, m14 = V13 / "metadata.json", V14 / "metadata.json"
    baseline, previous = v11.read_json(m13), v11.read_json(m14)
    references = verify_reference(context, baseline, previous)
    for path in (m13, m14, Path(__file__), MODULE_DIR / "hard_example_reweighting.py"):
        hashes[source_key(path)] = source_sha(path)
    run_key = fingerprint(dict(Protocol="V15-class-preserving-v1", References=[baseline["Run_Key"], previous["Run_Key"]],
                               Params=ref["Params"], Multipliers=MULTIPLIERS, Inputs=hashes, XGBoost=xgb.__version__,
                               Sklearn=sklearn_version, NumPy=np.__version__, Pandas=pd.__version__))
    weight_dir = OUT / "weights"
    weight_dir.mkdir(parents=True, exist_ok=True)
    audits, archive_hashes = [], {}
    # Validate every archived fold before starting any model fit.
    ready = {}
    for fold, split in folds.items():
        panel = clean.loc[split["train"]].reset_index(drop=True)
        require(set(panel.Customer_ID).isdisjoint(clean.loc[split["val"], "Customer_ID"]),
                f"{fold} dış validation müşterisi eğitimde bulundu.")
        source, current_hashes = archived_weights(fold, panel, references[fold])
        archive_hashes.update(current_hashes)
        weights, audit = class_preserving_weights(fold, source)
        audits.append(audit)
        weight_path = weight_dir / f"{fold}_class_preserving_weights.parquet"
        save(weight_path, weights.assign(Fold=fold))
        ready[fold] = (weights, current_hashes)
    audit = pd.concat(audits, ignore_index=True)
    save(weight_dir / "class_weight_totals.csv", audit)
    for fold, split in folds.items():
        weights, current_hashes = ready[fold]
        features = references[fold]["Keep"]
        expected_pipeline = ref["Pipeline_SHA256"][fold]
        digest = hashlib.sha256(weights[list(MULTIPLIERS)].to_numpy(dtype="<f8").tobytes()).hexdigest()
        pending = []
        for scenario in tuple(MULTIPLIERS)[1:]:
            key = fingerprint([run_key, scenario, fold, expected_pipeline, features, sha(references[fold]["Marker"]),
                               current_hashes, row_digest(weights.Source_Row), digest, row_digest(split["val"])])
            if complete(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, output_paths(scenario, fold)):
                print(f"{scenario}/{fold} · doğrulanmış checkpoint kullanıldı", flush=True)
            else:
                pending.append((scenario, key))
        if pending:
            v11.checked(v11.CV_DIR / fold / "preprocessing_pipeline.joblib", expected_pipeline, {})
            pipe, _ = fold_pipeline(fold)
            matrices = v13.outer_matrices(fold, split, clean, months, ref, pipe, rebuild)
            for scenario, key in pending:
                fit_outer(scenario, fold, features, ref["Params"], matrices, weights, months, key)
    return evaluate(run_key, ref, baseline, previous, references, {**hashes, **archive_hashes}, audit)

def checked_v14(scenario, fold):
    paths = v14.output_paths(scenario, fold)
    marker_path = V14 / "training_logs" / f"{scenario}_{fold}_complete.json"
    marker = v11.read_json(marker_path)
    require(complete(marker_path, marker["Key"], paths), f"V14/{scenario}/{fold} kayıtları doğrulanamadı.")
    return paths, marker_path, marker["Features"]


def paired_counts(frame, experiment, scenario, reference):
    counts = frame.groupby(["Fold", "True_Class"], as_index=False).agg(
        Rows=("Source_Row", "size"), Fixed=("Fixed", "sum"), Regressed=("Regressed", "sum"))
    return counts.assign(Experiment=experiment, Scenario=scenario, Against=reference,
                         Net=counts.Fixed - counts.Regressed)


def class_distribution(frame, experiment, scenario):
    rows = []
    for fold, subset in [("OOF", frame), *frame.groupby("Fold", sort=True)]:
        for label in LABELS:
            actual = int(subset.True_Class.eq(label).sum())
            predicted = int(subset.Predicted_Class.eq(label).sum())
            rows.append(dict(Experiment=experiment, Scenario=scenario, Fold=fold, Class=label, Rows=len(subset),
                             Actual_Rows=actual, Predicted_Rows=predicted, Actual_Share=actual / len(subset),
                             Predicted_Share=predicted / len(subset), Share_Gap=(predicted - actual) / len(subset)))
    return rows


def evaluate(run_key, ref, baseline_meta, old_meta, references, hashes, audit):
    _, source_oof, customers, cohort_inputs = v11.read_reference()
    source_oof = source_oof.sort_values("Source_Row").reset_index(drop=True)
    baseline_path = V13 / "predictions/S03/oof.parquet"
    baseline = pd.read_parquet(baseline_path).sort_values("Source_Row").reset_index(drop=True)
    pd.testing.assert_frame_equal(source_oof[v13.KEYS], baseline[v13.KEYS], check_dtype=False)
    baseline["Anonymous_Customer"] = source_oof.Anonymous_Customer
    eval_hashes = {**cohort_inputs, baseline_path.relative_to(ROOT).as_posix(): sha(baseline_path)}
    archive_models = []
    by_fold, by_class, oof_scores, oof_classes, cohort_rows, temporal_rows, distribution, changes = ([] for _ in range(8))
    old_frames = {}
    jobs = [("V13", "S00"), *[(exp, s) for exp in ("V14", "V15") for s in tuple(MULTIPLIERS)[1:]]]
    for experiment, scenario in jobs:
        frames = []
        for fold, ref_source in references.items():
            if experiment == "V13":
                paths = ref_source["Paths"]
                archive_models.append(dict(Fold=fold, Model=paths["model"].relative_to(ROOT).as_posix(),
                                           SHA256=sha(paths["model"]), Features=ref_source["Keep"]))
                eval_hashes[ref_source["Marker"].relative_to(ROOT).as_posix()] = sha(ref_source["Marker"])
            elif experiment == "V14":
                paths, marker, features = checked_v14(scenario, fold)
                require(features == ref_source["Keep"], f"V14/{scenario}/{fold} özellik sırası farklı.")
                eval_hashes[source_key(marker)] = source_sha(marker)
            else:
                paths = output_paths(scenario, fold)
            frames.append(pd.read_parquet(paths["predictions"]))
            labels = dict(Experiment=experiment, Scenario=scenario)
            by_fold.append(pd.read_csv(paths["metrics"]).assign(**labels))
            by_class.append(pd.read_csv(paths["classes"]).assign(**labels))
        predictions = pd.concat(frames, ignore_index=True).sort_values("Source_Row").reset_index(drop=True)
        if experiment == "V13":
            cols = v13.KEYS + ["Predicted_Class", *PROB]
            pd.testing.assert_frame_equal(baseline[cols], predictions[cols], check_exact=True)
        compared, timeline = v13.compare_predictions(baseline, predictions, customers, scenario)
        compared = compared.rename(columns={"V09_Predicted_Class": "V13_S03_Predicted_Class"})
        scores, classes = v13.score_predictions(compared.True_Class.map(TARGET), compared[PROB].to_numpy())
        if experiment in ("V13", "V14"):
            score_file = (V13 if experiment == "V13" else V14) / "metrics/oof_metrics.csv"
            recorded_scenario = "S03" if experiment == "V13" else scenario
            registered = pd.read_csv(score_file).set_index("Scenario").loc[recorded_scenario]
            for score in SCORES:
                np.testing.assert_allclose(scores[score], registered[score], rtol=0, atol=1e-10)
            eval_hashes[source_key(score_file)] = source_sha(score_file)
        oof_scores.append(dict(Experiment=experiment, Scenario=scenario, Multiplier=MULTIPLIERS[scenario], **scores))
        oof_classes.append(classes.assign(Experiment=experiment, Scenario=scenario))
        cohort, times = v13.special_scores(compared, timeline, scenario)
        cohort_rows.extend(dict(Experiment=experiment, **row) for row in cohort)
        temporal_rows.extend(dict(Experiment=experiment, **row) for row in times)
        distribution.extend(class_distribution(compared, experiment, scenario))
        changes.append(paired_counts(compared, experiment, scenario, "V13-S03"))
        if experiment == "V14":
            old_frames[scenario] = compared[v13.KEYS + ["Anonymous_Customer", "Predicted_Class"]]
        if experiment in ("V13", "V15"):
            folder = OUT / "predictions" / scenario
            folder.mkdir(parents=True, exist_ok=True)
            cols = v13.KEYS + ["Predicted_Class", *PROB, "Anonymous_Customer", "Cohort", "Label_Stability",
                               "V13_S03_Predicted_Class", "Fixed", "Regressed"]
            dest = compared[cols].rename(columns={"Fixed": "Fixed_vs_V13", "Regressed": "Regressed_vs_V13"}).copy()
            if experiment == "V15":
                direct, direct_timeline = v13.compare_predictions(old_frames[scenario], predictions, customers, scenario)
                changes.append(paired_counts(direct, experiment, scenario, "V14 eş çarpan"))
                direct_cohorts, direct_times = v13.special_scores(direct, direct_timeline, scenario)
                for row in cohort_rows[-len(direct_cohorts):]:
                    match = next(other for other in direct_cohorts if other["Cohort"] == row["Cohort"])
                    row.update(Fixed_vs_V14=match["Fixed"], Regressed_vs_V14=match["Regressed"])
                for row in temporal_rows[-len(direct_times):]:
                    match = next(other for other in direct_times if other["Direction"] == row["Direction"])
                    row.update(Fixed_vs_V14=match["Fixed"], Regressed_vs_V14=match["Regressed"])
                dest["V14_Predicted_Class"] = direct.V09_Predicted_Class
                dest["Fixed_vs_V14"] = direct.Fixed
                dest["Regressed_vs_V14"] = direct.Regressed
            save(folder / "oof.parquet", dest.assign(Scenario=scenario, Experiment=experiment))

    save(OUT / "models" / "S00_V13_S03_reference.json", archive_models)
    fold = pd.concat(by_fold, ignore_index=True)
    classes = pd.concat(by_class, ignore_index=True)
    classes_val = classes.loc[classes.Split.eq("val")]
    class_mean = classes_val.groupby(["Experiment", "Scenario", "Class"])[["Precision", "Recall", "F1"]].agg(["mean", "std"])
    class_mean.columns = ["_".join(col) for col in class_mean.columns]
    ids = ["Experiment", "Scenario", "Fold"]
    val = fold.loc[fold.Split.eq("val")].merge(
        fold.loc[fold.Split.eq("train"), [*ids, "Log_Loss"]].rename(columns={"Log_Loss": "Train_Log_Loss"}),
        on=ids, validate="one_to_one")
    val["Log_Loss_Gap"] = val.Log_Loss - val.Train_Log_Loss
    oof = pd.DataFrame(oof_scores)
    add_deltas(oof, SCORES)
    add_deltas(val, [*SCORES, "Log_Loss_Gap"], key_columns=("Fold",))
    cols = [*SCORES, "Log_Loss_Gap", *[c for c in val if c.startswith("Delta_")]]
    summary = val.groupby(["Experiment", "Scenario"])[cols].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    cohorts = pd.DataFrame(cohort_rows).rename(columns={"Fixed": "Fixed_vs_V13", "Regressed": "Regressed_vs_V13"})
    add_deltas(cohorts, SCORES, key_columns=("Cohort",))
    temporal = pd.DataFrame(temporal_rows).rename(columns={"Fixed": "Fixed_vs_V13", "Regressed": "Regressed_vs_V13"})
    add_deltas(temporal, ["Accuracy", "Exact_Transition_Rate"], key_columns=("Direction",))
    distrib = pd.DataFrame(distribution)
    add_deltas(distrib, ["Predicted_Share"], key_columns=("Fold", "Class"))
    tables = {
        "fold_metrics": fold, "fold_comparison": val, "fold_summary": summary.reset_index(),
        "oof_metrics": oof, "fold_class_metrics": classes, "fold_class_summary": class_mean.reset_index(),
        "oof_class_metrics": pd.concat(oof_classes, ignore_index=True), "predicted_class_distribution": distrib,
        "paired_corrections": pd.concat(changes, ignore_index=True), "cohort_metrics": cohorts,
        "temporal_transition_metrics": temporal,
    }
    for name, table in tables.items():
        save(OUT / "metrics" / f"{name}.csv", table)
    save(OUT / "metadata.json", dict(Run_Key=run_key, Reference="V13-S03", V13_Run_Key=baseline_meta["Run_Key"],
         V14_Run_Key=old_meta["Run_Key"], Features={f: r["Keep"] for f, r in references.items()},
         Params=ref["Params"], Multipliers=MULTIPLIERS, Maximum_Class_Weight_Residual=float(audit.Total_Difference.abs().max()),
         Sources_SHA256={**hashes, **eval_hashes}, Outer_Training_Fits=15, OOF_CV_Rows=70000))
    report = write_report(oof, summary.reset_index(), distrib, cohorts, temporal, audit)
    figures(summary.reset_index(), distrib, cohorts)
    return tables, audit, report


def add_deltas(table, metrics, key_columns=()):
    baseline = table.loc[table.Experiment.eq("V13")].set_index(list(key_columns)) if key_columns else table.loc[
        table.Experiment.eq("V13")]
    same_multiplier = table.loc[table.Experiment.eq("V14")].set_index(["Scenario", *key_columns])
    match = table.Experiment.eq("V15")
    for metric in metrics:
        if not key_columns:
            against_base = baseline[metric].iloc[0]
        elif len(key_columns) == 1:
            against_base = baseline[metric].reindex(table[key_columns[0]]).to_numpy()
        else:
            against_base = baseline[metric].reindex(pd.MultiIndex.from_frame(table[list(key_columns)])).to_numpy()
        table[f"Delta_{metric}_vs_V13"] = table[metric] - against_base
        against_v14 = table.loc[match, ["Scenario", *key_columns]]
        index = against_v14.Scenario if not key_columns else pd.MultiIndex.from_frame(against_v14)
        table[f"Delta_{metric}_vs_V14"] = np.nan
        table.loc[match, f"Delta_{metric}_vs_V14"] = table.loc[match, metric].to_numpy() - same_multiplier[metric].reindex(index).to_numpy()


def write_report(oof, summary, distribution, cohorts, temporal, audit):
    standard = distribution.loc[distribution.Fold.eq("OOF") & distribution.Class.eq("Standard")].set_index(
        ["Experiment", "Scenario"])
    systemic = cohorts.loc[cohorts.Cohort.eq("Sistematik · tümü")].set_index(["Experiment", "Scenario"])
    transitions = temporal.loc[temporal.Direction.eq("Gerçek geçiş")].set_index(["Experiment", "Scenario"])
    results = oof.set_index(["Experiment", "Scenario"])
    bullets = []
    for scenario in tuple(MULTIPLIERS)[1:]:
        key = ("V15", scenario)
        current, old = results.loc[key], results.loc[("V14", scenario)]
        mix = standard.loc[key]
        cohort = systemic.loc[key]
        bullets.append(f"- **{scenario} · {MULTIPLIERS[scenario]:g}x** · OOF Macro F1 {current.Macro_F1:.6f} "
                       f"(V14 {old.Macro_F1:.6f}), Accuracy {current.Accuracy:.6f}, Log Loss {current.Log_Loss:.6f}. "
                       f"Standard tahmin payı %{100 * mix.Predicted_Share:.2f} "
                       f"(eş çarpanlı V14’e göre {100 * mix.Delta_Predicted_Share_vs_V14:+.2f} yüzde puan). "
                       f"Sistematik kohortta V13-S03’e göre {int(cohort.Fixed_vs_V13)} düzelen, "
                       f"{int(cohort.Regressed_vs_V13)} bozulan ay. Gerçek geçiş ayı doğruluğu "
                       f"%{100 * transitions.loc[key, 'Accuracy']:.2f}.")
    best = summary.loc[summary.Experiment.eq("V15")].nlargest(1, "Macro_F1_mean").iloc[0]
    base = results.loc[("V13", "S00")]
    text = f"""# V15 · Sınıf ağırlığını koruyan zor müşteri ağırlıkları

V13-S03’ün birleşik OOF Macro F1 değeri {base.Macro_F1:.6f}. V14 zorluk kayıtları, aynı F1–F5 dış fold’ları ve 40–42 özellikli V13-S03 listeleri kullanıldı. Her sınıf için ham ağırlıklar W09 sınıf toplamına yeniden ölçeklendi. Fold ve sınıf bazında en büyük mutlak toplam farkı {audit.Total_Difference.abs().max():.3g}.

{chr(10).join(bullets)}

V15 içinde en yüksek ortalama fold Macro F1 **{best.Scenario}** senaryosunda. Eşleştirilmiş fold farkları ve sınıf bazlı Precision, Recall ve F1 ile birlikte değerlendirilmelidir. Standard payındaki değişim, tahminlerin sınıflar arasında nasıl dağıldığını gösterir. Kayıtlı 729 müşteri yalnız değerlendirmede kullanıldı. Bu karşılaştırma dış CV performansıdır.
"""
    save(OUT / "V15_Class_Preserving_Hard_Example_Reweighting_Raporu.md", text)
    return text


def figures(summary, distribution, cohorts):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    scenarios = list(MULTIPLIERS)[1:]
    labels = [f"{MULTIPLIERS[s]:g}x" for s in scenarios]

    def finish(ax, name):
        ax.figure.tight_layout()
        ax.figure.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close(ax.figure)

    _, ax = plt.subplots(figsize=(7.5, 4))
    for experiment, offset, color in (("V14", -.08, "#ad542b"), ("V15", .08, "#256b89")):
        data = summary.loc[summary.Experiment.eq(experiment)].set_index("Scenario").loc[scenarios]
        ax.errorbar(np.arange(3) + offset, data.Delta_Macro_F1_vs_V13_mean, yerr=data.Delta_Macro_F1_vs_V13_std,
                    fmt="o", capsize=4, color=color, label=experiment)
    ax.axhline(0, color="#444444", linewidth=.8)
    ax.set_xticks(range(3), labels)
    ax.set(title="V13-S03’e göre eşleştirilmiş fold Macro F1 farkı", ylabel="Ortalama ± örnek standart sapması")
    ax.legend()
    finish(ax, "01_fold_macro_f1.png")

    view = distribution.loc[distribution.Fold.eq("OOF") & distribution.Class.eq("Standard")]
    ax = view.loc[view.Experiment.ne("V13")].pivot(index="Scenario", columns="Experiment",
                                                     values="Predicted_Share").plot.bar(rot=0, figsize=(7.5, 4))
    baseline = view.loc[view.Experiment.eq("V13"), "Predicted_Share"].iloc[0]
    ax.axhline(baseline, color="#444444", linestyle="--", label="V13-S03")
    ax.set_xticks(range(3), labels)
    ax.set(title="Standard sınıfına atanan OOF tahminlerinin payı", ylabel="Tahmin payı", xlabel="Zor müşteri çarpanı")
    ax.legend()
    finish(ax, "02_standard_prediction_share.png")

    selection = cohorts.loc[cohorts.Cohort.eq("Sistematik · tümü") & cohorts.Experiment.ne("V13")].copy()
    selection["Net"] = selection.Fixed_vs_V13 - selection.Regressed_vs_V13
    ax = selection.pivot(index="Scenario", columns="Experiment", values="Net").plot.bar(rot=0, figsize=(7.5, 4))
    ax.axhline(0, color="#444444", linewidth=.8)
    ax.set_xticks(range(3), labels)
    ax.set(title="729 sistematik hata müşterisinde net değişim", ylabel="V13-S03’e göre düzeltilen − bozulan ay", xlabel="")
    finish(ax, "03_systematic_error_cohort.png")
