"""Checkpointed V14 customer reweighting on the frozen V13-S03 outer folds."""
import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from . import nested_feature_selection as v13
from . import systematic_error_shap as v11
from .nested_feature_selection import commit, complete, fingerprint, row_digest
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, V09, require, save, sha
from ._layout import source_key, source_sha

V13 = v11.HIST / "V13"
OUT = v11.HIST / "V14"
MULTIPLIERS = {"S00": 1.0, "S01": 1.5, "S02": 2.0, "S03": 3.0}
MIN_WRONG_MONTHS = 6


def reference_setup(base, ref, folds):
    require(base["V09_Run_ID"] == ref["Run_ID"] and base["XGBoost_Params"] == ref["Params"]
            and base["Inner_Folds"] == base["Outer_Folds"] == len(FOLDS)
            and base["OOF_Rows_Per_Scenario"] == 70000 and base["W09"] == "sqrt_balanced normalized to mean 1",
            "V13-S03 referans konfigürasyonu güncel ortak fold'larla uyuşmuyor.")
    references = {}
    names = ref["Features"]
    for fold in FOLDS:
        feature_path = V13 / "features" / f"S03_{fold}.json"
        features = v11.read_json(feature_path)
        require(features["Scenario"] == "S03" and features["Fold"] == fold, "V13 özellik listesi yanlış fold'a ait.")
        keep = features["Retained"]
        require(40 <= len(keep) <= 42 and keep == [name for name in names if name in keep]
                and features["Removed"] == [name for name in names if name not in keep],
                f"{fold} V13-S03 özellik listesi geçersiz.")
        train_rows, val_rows = (folds[fold][s] for s in ("train", "val"))
        pipeline_hash = ref["Pipeline_SHA256"][fold]
        select_key = fingerprint([base["Run_Key"], fold, row_digest(train_rows), pipeline_hash])
        require(features["Selection_Key"] == select_key, f"{fold} V13 seçim kökeni farklı.")
        marker = V13 / "training_logs" / f"S03_{fold}_complete.json"
        paths = v13.output_paths("S03", fold)
        model_key = fingerprint([select_key, "S03", fold, pipeline_hash, keep, row_digest(val_rows)])
        require(complete(marker, model_key, paths) and v11.read_json(marker)["Features"] == keep,
                f"{fold} V13-S03 model veya kayıtlı sonuçları doğrulanamadı.")
        references[fold] = dict(Keep=keep, Selection_Key=select_key, Paths=paths, Marker=marker,
                               Features_Path=feature_path)
    return references


def validate_inner(predictions, valid, inner, months):
    expected = valid[["Source_Row", "Customer_ID"]].assign(
        Month_Number=valid.Month.map(months), True_Class=valid.Credit_Score, Fold=inner)
    pd.testing.assert_frame_equal(predictions[expected.columns], expected, check_dtype=False)
    p = predictions[PROB].to_numpy()
    require(predictions.Source_Row.is_unique and np.isfinite(p).all() and (p >= 0).all()
            and np.allclose(p.sum(axis=1), 1, atol=1e-6)
            and np.array_equal(p.argmax(axis=1), predictions.Predicted_Class.map(TARGET)),
            f"{inner} iç OOF tahminleri geçersiz.")
    return predictions


def archive_inner(outer, inner, selection_key, train, valid, names, months, expected_policy):
    folder = V13 / "selection_cache" / outer / inner
    train_digest, val_digest = row_digest(train.Source_Row), row_digest(valid.Source_Row)
    inner_key = fingerprint([selection_key, inner, train_digest, val_digest])
    marker = folder / "fit_complete.json"
    path = folder / "predictions.parquet"
    audit_path = folder / "fit_audit.json"
    model = folder / "model.json"
    try:
        proof = v11.read_json(marker)
        require(proof["Key"] == inner_key, "V13 iç checkpoint anahtarı farklı.")
        for name, source in {"audit": audit_path, "predictions": path, "model": model}.items():
            require(sha(source) == proof["Files"][name], f"V13 iç checkpoint dosya özeti farklı: {source.name}")
        audit = v11.read_json(audit_path)
        require(audit["Fit_Source_SHA256"] == train_digest and audit["Val_Source_SHA256"] == val_digest
                and audit["Outlier"]["Policy"] == expected_policy
                and audit["Outlier"]["Fit_Source_SHA256"] == train_digest
                and audit["Fit_Customers"] == train.Customer_ID.nunique()
                and audit["Val_Customers"] == valid.Customer_ID.nunique(),
                "V13 iç preprocessing eğitim kapsamı doğrulanamadı.")
        model_info = v11.read_json(model)["learner"]
        require(model_info["feature_names"] == names
                and model_info["objective"]["name"] == "multi:softprob"
                and int(model_info["learner_model_param"]["num_feature"]) == len(names),
                "V13 iç model 87 özellikli referans şemasına uymuyor.")
        return validate_inner(pd.read_parquet(path), valid, inner, months), "V13"
    except (OSError, KeyError, TypeError, ValueError, AssertionError) as error:
        print(f"{outer}/{inner} · V13 iç kayıt kullanılamadı ({error}); V14 iç önbelleği kontrol ediliyor.", flush=True)
        return None, None


def fallback_inner(outer, inner, key, train, valid, template, rebuild, names, params, months):
    folder = OUT / "difficulty_cache" / outer / "inner" / inner
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"predictions": folder / "predictions.parquet", "audit": folder / "fit_audit.json"}
    marker = folder / "complete.json"
    if complete(marker, key, paths):
        return validate_inner(pd.read_parquet(paths["predictions"]), valid, inner, months), "V14 önbelleği"
    print(f"{outer}/{inner} · yalnız iç eğitim müşterilerinde preprocessing ve W09 fit", flush=True)
    pipe = clone(template).fit_cleaned(train)
    audit = pipe.outliers_.metadata()
    require(audit["Policy"] == template.outliers_.metadata()["Policy"]
            and audit["Fit_Source_SHA256"] == row_digest(train.Source_Row), "İç preprocessing eğitim kapsamı farklı.")
    x, _ = v13.encode_panel(pipe, train, rebuild, names)
    v, _ = v13.encode_panel(pipe, valid, rebuild, names)
    require(x.columns.equals(v.columns), "İç eğitim ve validation şemaları farklı.")
    # Replicate V13's canonical input for columns absent from the fitted inner pipeline.
    x = x.reindex(columns=names, fill_value=0)
    v = v.reindex(columns=names, fill_value=0)
    model, elapsed, counts, weights = v13.fit_model(params, x, train.Credit_Score.map(TARGET).to_numpy(),
                                                   v, valid.Credit_Score.map(TARGET).to_numpy())
    probabilities = model.get_booster().inplace_predict(v.to_numpy(dtype=np.float32))
    predictions = v13.frame_predictions(valid, inner, probabilities, months)
    validate_inner(predictions, valid, inner, months)
    save(paths["predictions"], predictions)
    save(paths["audit"], dict(Fit_Source_SHA256=row_digest(train.Source_Row),
                              Val_Source_SHA256=row_digest(valid.Source_Row), Outlier=audit,
                              Counts=counts.tolist(), Weights=weights.tolist(), Train_Seconds=elapsed))
    commit(marker, key, paths)
    return predictions, "V14 fit"


def difficulty(outer, outer_key, pipeline, panel, ref, baseline, selection_key, rebuild, months):
    folder = OUT / "difficulty_cache" / outer
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"customers": folder / "customer_difficulty.parquet", "provenance": folder / "inner_sources.csv"}
    marker = folder / "complete.json"
    base_sources = []
    for inner in FOLDS:
        folder_v13 = V13 / "selection_cache" / outer / inner
        for name in ("fit_complete.json", "fit_audit.json", "predictions.parquet", "model.json"):
            path = folder_v13 / name
            base_sources.append(sha(path) if path.is_file() else None)
    key = fingerprint([outer_key, MIN_WRONG_MONTHS, base_sources])
    if complete(marker, key, paths):
        customers = pd.read_parquet(paths["customers"])
        require(customers.Customer_ID.is_unique and set(customers.Customer_ID) == set(panel.Customer_ID)
                and customers.Months.eq(8).all()
                and customers.Hard.equals(customers.Wrong_Months.ge(MIN_WRONG_MONTHS)),
                "Zor müşteri önbelleği dış eğitimle uyuşmuyor.")
        print(f"{outer} · zor müşteri önbelleği kullanıldı", flush=True)
        return customers, key
    panel = panel.reset_index(drop=True)
    names, params = ref["Features"], ref["Params"]
    seed = baseline["Selection_Config"]["seed"]
    policy = pipeline.outliers_.metadata()["Policy"]
    splits = StratifiedGroupKFold(n_splits=len(FOLDS), shuffle=True, random_state=seed)
    evidence, chunks = [], []
    for inner, (fit, val) in zip(FOLDS, splits.split(panel, panel.Credit_Score, panel.Customer_ID), strict=True):
        train, valid = (panel.iloc[ix].reset_index(drop=True) for ix in (fit, val))
        require(set(train.Customer_ID).isdisjoint(valid.Customer_ID) and set(train.Credit_Score) == set(LABELS)
                and set(valid.Credit_Score) == set(LABELS), f"{outer}/{inner} iç grup veya hedef kapsamı farklı.")
        predictions, source = archive_inner(outer, inner, selection_key, train, valid, names, months, policy)
        if predictions is None:
            fit_key = fingerprint([outer_key, inner, seed, row_digest(train.Source_Row), row_digest(valid.Source_Row)])
            predictions, source = fallback_inner(outer, inner, fit_key, train, valid, pipeline, rebuild, names, params, months)
        evidence.append(dict(Fold=outer, Inner_Fold=inner, Source=source, Fit_Rows=len(train), OOF_Rows=len(valid),
                             Fit_Source_SHA256=row_digest(train.Source_Row), OOF_Source_SHA256=row_digest(valid.Source_Row)))
        chunks.append(predictions)
    oof = pd.concat(chunks, ignore_index=True).sort_values(["Customer_ID", "Month_Number"])
    require(oof.Source_Row.is_unique and len(oof) == len(panel) and set(oof.Source_Row) == set(panel.Source_Row),
            f"{outer} iç OOF, dış eğitim satırlarını tam bir kez kapsamıyor.")
    group = oof.groupby("Customer_ID", sort=False)
    require(group.Fold.nunique().eq(1).all()
            and group.Month_Number.agg(tuple).map(lambda values: values == tuple(range(1, 9))).all(),
            f"{outer} iç OOF müşteri ve ay üyeliği farklı.")
    oof["Wrong"] = oof.True_Class.ne(oof.Predicted_Class)
    customers = oof.groupby("Customer_ID", as_index=False).agg(
        Months=("Source_Row", "size"), Wrong_Months=("Wrong", "sum"), Inner_Fold=("Fold", "first"),
        Profile=("True_Class", lambda dates: dates.iloc[0] if dates.nunique() == 1 else "Değişken"))
    customers["Hard"] = customers.Wrong_Months.ge(MIN_WRONG_MONTHS)
    print(f"{outer} · {customers.Hard.sum():,}/{len(customers):,} zor müşteri", flush=True)
    save(paths["customers"], customers)
    save(paths["provenance"], pd.DataFrame(evidence))
    commit(marker, key, paths)
    return customers, key


def weight_table(fold, train, customers, reference):
    x = train[["Source_Row", "Customer_ID"]].assign(True_Class=train.Credit_Score)
    x = x.join(customers.set_index("Customer_ID")[["Hard", "Wrong_Months", "Inner_Fold"]], on="Customer_ID")
    require(x.Hard.notna().all() and x.Source_Row.is_unique, f"{fold} ağırlık satırları dış eğitimi kapsamıyor.")
    w09, counts, normalized = v13.w09(x.True_Class.map(TARGET).to_numpy())
    base_weights = v11.read_json(reference["Paths"]["weights"])
    require(base_weights["Classes"] == LABELS, f"{fold} V13 sınıf sırası farklı.")
    np.testing.assert_array_equal(counts, base_weights["Counts"])
    np.testing.assert_allclose(normalized, base_weights["Weights"], atol=1e-12, rtol=0)
    x["W09"] = w09
    totals = []
    for scenario, multiplier in MULTIPLIERS.items():
        raw = w09 * np.where(x.Hard, multiplier, 1.0)
        x[scenario] = raw / raw.mean()
        np.testing.assert_allclose(x[scenario].mean(), 1, atol=1e-12, rtol=0)
        for (label, hard), block in x.groupby(["True_Class", "Hard"], sort=True):
            totals.append(dict(Fold=fold, Scenario=scenario, Multiplier=multiplier, True_Class=label, Hard=bool(hard),
                               Rows=len(block), Customers=block.Customer_ID.nunique(), Mean_Weight=block[scenario].mean(),
                               Weight_Sum=block[scenario].sum(), Normalization_Divisor=raw.mean()))
    return x, pd.DataFrame(totals)

def output_paths(scenario, fold):
    return {name: OUT / path for name, path in {
        "model": f"models/{scenario}/{fold}.json", "metrics": f"metrics/{scenario}_{fold}.csv",
        "classes": f"metrics/{scenario}_{fold}_classes.csv", "predictions": f"predictions/{scenario}/{fold}.parquet",
        "log": f"training_logs/{scenario}_{fold}.csv",
    }.items()}


def train_outer(scenario, fold, features, params, matrices, weights, months, key):
    paths = output_paths(scenario, fold)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    (xt, train, yt), (xv, val, yv) = matrices["train"], matrices["val"]
    np.testing.assert_array_equal(train.Source_Row, weights.Source_Row)
    require(xt[features].columns.tolist() == xv[features].columns.tolist() == features, "V13 özellik sırası değişmiş.")
    model = xgb.XGBClassifier(**params)
    print(f"{scenario}/{fold} · {len(features)} özellik · zor müşteri {MULTIPLIERS[scenario]:g}x", flush=True)
    started = perf_counter()
    model.fit(xt[features], yt, sample_weight=weights[scenario].to_numpy(), eval_set=[(xt[features], yt), (xv[features], yv)],
              verbose=50)
    elapsed = perf_counter() - started
    booster = model.get_booster()
    require(booster.feature_names == features and booster.num_boosted_rounds() == params["n_estimators"]
            and np.array_equal(model.classes_, v13.CODES), "V14 model özellikleri, sınıfları veya tur sayısı farklı.")
    v13.write_model(paths["model"], model)
    logs = model.evals_result()
    loss_series = [logs[f"validation_{i}"]["mlogloss"] for i in range(2)]
    require(all(len(series) == params["n_estimators"] for series in loss_series), "Ağırlıksız öğrenme logu eksik.")
    metrics, classes = [], []
    for i, (split, x, y, panel) in enumerate((("train", xt, yt, train), ("val", xv, yv, val))):
        probs = model.predict_proba(x[features])
        stats, per_class = v13.score_predictions(y, probs)
        np.testing.assert_allclose(stats["Log_Loss"], loss_series[i][-1], atol=2e-6, rtol=1e-6)
        metrics.append(dict(Scenario=scenario, Fold=fold, Split=split, Features=len(features), Train_Seconds=elapsed, **stats))
        classes.append(per_class.assign(Scenario=scenario, Fold=fold, Split=split))
        if split == "val":
            save(paths["predictions"], v13.frame_predictions(panel, fold, probs, months).assign(Scenario=scenario))
    save(paths["metrics"], pd.DataFrame(metrics))
    save(paths["classes"], pd.concat(classes, ignore_index=True))
    save(paths["log"], pd.DataFrame(dict(Round=range(1, params["n_estimators"] + 1),
                                        Train_Log_Loss=loss_series[0], Validation_Log_Loss=loss_series[1])))
    commit(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, paths, Features=features)


def run():
    ref, _, clean, months, folds, fold_pipeline, rebuild, _, hashes = v13.load_context()
    base_path = V13 / "metadata.json"
    base = v11.read_json(base_path)
    reference = reference_setup(base, ref, folds)
    for key, digest in hashes.items():
        if key.startswith("data/") or key.startswith("outputs/CreditScore_Preprocessing/") or key.endswith(
                ("credit_score_features.py", "credit_score_imputation.py", "temporal_credit_features.py",
                 "09_XGBoost_Updated_Preprocessing.ipynb")):
            require(base["Sources_SHA256"].get(key) == digest, f"Ortak preprocessing V13'ten farklı: {key}")
    hashes[source_key(base_path)] = source_sha(base_path)
    hashes[source_key(Path(__file__))] = source_sha(Path(__file__))
    run_key = fingerprint(dict(Protocol="V14-customer-w09-v1", Reference=base["Run_Key"], Params=ref["Params"],
                               Minimum=MIN_WRONG_MONTHS, Multipliers=MULTIPLIERS, Inputs=hashes,
                               XGBoost=xgb.__version__, Sklearn=sklearn_version, NumPy=np.__version__, Pandas=pd.__version__))
    weight_dir = OUT / "weights"
    weight_dir.mkdir(parents=True, exist_ok=True)
    distributions, fold_counts, profile_counts, source_logs = [], [], [], []
    for fold, split in folds.items():
        panel = clean.loc[split["train"]].reset_index(drop=True)
        require(set(panel.Customer_ID).isdisjoint(clean.loc[split["val"], "Customer_ID"]),
                "Dış validation müşterisi dış eğitimde bulundu.")
        expected_pipeline = ref["Pipeline_SHA256"][fold]
        v11.checked(v11.CV_DIR / fold / "preprocessing_pipeline.joblib", expected_pipeline, {})
        pipe, _ = fold_pipeline(fold)
        current = reference[fold]
        keep = current["Keep"]
        fold_key = fingerprint([run_key, fold, row_digest(panel.Source_Row), expected_pipeline, current["Selection_Key"]])
        hard, cache_key = difficulty(fold, fold_key, pipe, panel, ref, base, current["Selection_Key"], rebuild, months)
        weights, info = weight_table(fold, panel, hard, current)
        weight_path = weight_dir / f"{fold}_training_weights.parquet"
        save(weight_path, weights.assign(Fold=fold))
        distributions.append(info)
        fold_counts.append(dict(Fold=fold, Train_Rows=len(panel), Customers=len(hard), Hard_Customers=int(hard.Hard.sum()),
                                Hard_Rate=hard.Hard.mean(), Mean_Wrong_Months=hard.Wrong_Months.mean()))
        profile_counts.append(hard.groupby(["Profile", "Hard"]).size().rename("Customers").reset_index().assign(Fold=fold))
        source_logs.append(pd.read_csv(OUT / "difficulty_cache" / fold / "inner_sources.csv"))
        pending = []
        weight_values = weights[list(MULTIPLIERS)].to_numpy(dtype="<f8")
        # Hash logical values so the fold checkpoint also works across harmless Parquet rewrites.
        weights_key = fingerprint([row_digest(weights.Source_Row), hashlib.sha256(weight_values.tobytes()).hexdigest()])
        for scenario in tuple(MULTIPLIERS)[1:]:
            key = fingerprint([fold_key, cache_key, scenario, weights_key, keep, row_digest(split["val"]),
                               sha(current["Marker"])])
            if complete(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, output_paths(scenario, fold)):
                print(f"{scenario}/{fold} · doğrulanmış checkpoint kullanıldı", flush=True)
            else:
                pending.append((scenario, key))
        if pending:
            matrices = v13.outer_matrices(fold, split, clean, months, ref, pipe, rebuild)
            for scenario, key in pending:
                train_outer(scenario, fold, keep, ref["Params"], matrices, weights, months, key)
    sizes = pd.DataFrame(fold_counts)
    save(weight_dir / "hard_customers_by_fold.csv", sizes)
    save(weight_dir / "hard_customers_by_label_profile.csv", pd.concat(profile_counts, ignore_index=True))
    save(weight_dir / "weights_by_fold_class_and_difficulty.csv", pd.concat(distributions, ignore_index=True))
    save(weight_dir / "inner_prediction_sources.csv", pd.concat(source_logs, ignore_index=True))
    return evaluate(run_key, ref, base, reference, hashes, sizes)


def evaluate(run_key, ref, base, references, hashes, sizes):
    _, v09_oof, customers, evaluation_inputs = v11.read_reference()
    v09_oof = v09_oof.sort_values("Source_Row").reset_index(drop=True)
    baseline = pd.read_parquet(V13 / "predictions/S03/oof.parquet").sort_values("Source_Row").reset_index(drop=True)
    pd.testing.assert_frame_equal(v09_oof[v13.KEYS], baseline[v13.KEYS], check_dtype=False)
    baseline["Anonymous_Customer"] = v09_oof.Anonymous_Customer
    fold_metrics, class_metrics, model_refs = [], [], []
    for fold, record in references.items():
        paths = record["Paths"]
        cols = v13.KEYS + ["Predicted_Class", *PROB]
        expected = baseline.loc[baseline.Fold.eq(fold), cols].set_index("Source_Row").sort_index()
        stored = pd.read_parquet(paths["predictions"])[cols].set_index("Source_Row").sort_index()
        pd.testing.assert_frame_equal(expected, stored, check_exact=True)
        fold_metrics.append(pd.read_csv(paths["metrics"]).assign(Scenario="S00"))
        class_metrics.append(pd.read_csv(paths["classes"]).assign(Scenario="S00"))
        model_refs.append(dict(Fold=fold, Model=paths["model"].relative_to(ROOT).as_posix(),
                               SHA256=sha(paths["model"]), Features=record["Keep"]))
    save(OUT / "models" / "S00_V13_S03_reference.json", model_refs)
    pooled, pooled_classes, cohort_rows, transition_rows, paired = [], [], [], [], []
    for scenario in MULTIPLIERS:
        if scenario == "S00":
            predictions = baseline
        else:
            paths = [output_paths(scenario, fold) for fold in FOLDS]
            predictions = pd.concat([pd.read_parquet(p["predictions"]) for p in paths])
            predictions = predictions.sort_values("Source_Row").reset_index(drop=True)
            fold_metrics.extend(pd.read_csv(p["metrics"]) for p in paths)
            class_metrics.extend(pd.read_csv(p["classes"]) for p in paths)
        compared, timeline = v13.compare_predictions(baseline, predictions, customers, scenario)
        compared = compared.rename(columns={"V09_Predicted_Class": "V13_S03_Predicted_Class"})
        metrics, classes = v13.score_predictions(compared.True_Class.map(TARGET), compared[PROB].to_numpy())
        if scenario == "S00":
            recorded = pd.read_csv(V13 / "metrics/oof_metrics.csv").set_index("Scenario").loc["S03"]
            for metric in ("Macro_F1", "Accuracy", "Log_Loss"):
                np.testing.assert_allclose(metrics[metric], recorded[metric], atol=1e-10, rtol=0)
        pooled.append(dict(Scenario=scenario, **metrics))
        pooled_classes.append(classes.assign(Scenario=scenario))
        cohorts, transitions = v13.special_scores(compared, timeline, scenario)
        cohort_rows.extend(cohorts)
        transition_rows.extend(transitions)
        table = compared.groupby(["Fold", "True_Class"], as_index=False).agg(
            Rows=("Source_Row", "size"), Fixed=("Fixed", "sum"), Regressed=("Regressed", "sum"))
        paired.append(table.assign(Scenario=scenario, Net=table.Fixed - table.Regressed))
        dest = OUT / "predictions" / scenario
        dest.mkdir(parents=True, exist_ok=True)
        columns = v13.KEYS + ["Scenario", "Predicted_Class", *PROB, "V13_S03_Predicted_Class", "Anonymous_Customer",
                              "Cohort", "Label_Stability", "Fixed", "Regressed"]
        save(dest / "oof.parquet", compared[columns])
    by_fold = pd.concat(fold_metrics, ignore_index=True)
    val = by_fold.loc[by_fold.Split.eq("val")].copy()
    train_loss = by_fold.loc[by_fold.Split.eq("train"), ["Scenario", "Fold", "Log_Loss"]]
    val = val.merge(train_loss.rename(columns={"Log_Loss": "Train_Log_Loss"}), on=["Scenario", "Fold"], validate="one_to_one")
    val["Log_Loss_Gap"] = val.Log_Loss - val.Train_Log_Loss
    control = val.loc[val.Scenario.eq("S00")].set_index("Fold")
    metrics = ["Macro_F1", "Accuracy", "Log_Loss", "Log_Loss_Gap"]
    for name in metrics:
        val[f"Delta_{name}"] = val[name] - val.Fold.map(control[name])
    summary = val.groupby("Scenario")[metrics + [f"Delta_{name}" for name in metrics]].agg(["mean", "std"])
    summary.columns = ["_".join(keys) for keys in summary.columns]
    oof = pd.DataFrame(pooled)
    oof_metrics = ["Macro_F1", "Accuracy", "Log_Loss"]
    for metric in oof_metrics:
        oof[f"Delta_{metric}"] = oof[metric] - oof.loc[oof.Scenario.eq("S00"), metric].iloc[0]
    cohorts = pd.DataFrame(cohort_rows)
    temporal = pd.DataFrame(transition_rows)
    for name in ("Accuracy", "Macro_F1", "Log_Loss"):
        by_cohort = cohorts.loc[cohorts.Scenario.eq("S00")].set_index("Cohort")[name]
        cohorts[f"Delta_{name}"] = cohorts[name] - cohorts.Cohort.map(by_cohort)
    stats = {"fold_metrics": by_fold, "fold_comparison": val, "fold_summary": summary.reset_index(),
             "oof_metrics": oof, "fold_class_metrics": pd.concat(class_metrics, ignore_index=True),
             "oof_class_metrics": pd.concat(pooled_classes, ignore_index=True),
             "corrections_by_fold_class": pd.concat(paired, ignore_index=True), "cohort_metrics": cohorts,
             "temporal_transition_metrics": temporal}
    for name, table in stats.items():
        save(OUT / "metrics" / f"{name}.csv", table)
    oof_source = V13 / "predictions/S03/oof.parquet"
    evaluation_inputs[oof_source.relative_to(ROOT).as_posix()] = sha(oof_source)
    save(OUT / "metadata.json", dict(Run_Key=run_key, Reference="V13-S03", Reference_Run_Key=base["Run_Key"],
         XGBoost_Params=ref["Params"], Multipliers=MULTIPLIERS, Hard_Min_Wrong_Months=MIN_WRONG_MONTHS,
         Features={fold: record["Keep"] for fold, record in references.items()},
         Sources_SHA256={**hashes, **evaluation_inputs}, Outer_Training_Fits=15))
    report = write_report(summary, oof, cohorts, temporal, sizes)
    figures(summary, cohorts, temporal)
    return stats, sizes, report


def write_report(summary, oof, cohorts, temporal, sizes):
    lines = []
    for scenario, data in summary.iterrows():
        score = oof.set_index("Scenario").loc[scenario]
        systemic = cohorts.loc[cohorts.Scenario.eq(scenario) & cohorts.Cohort.eq("Sistematik · tümü")].iloc[0]
        transition = temporal.loc[temporal.Scenario.eq(scenario) & temporal.Direction.eq("Gerçek geçiş")].iloc[0]
        lines.append(f"- **{scenario} · {MULTIPLIERS[scenario]:g}x**. Fold Macro F1 {data.Macro_F1_mean:.6f} "
                     f"± {data.Macro_F1_std:.6f}, OOF Macro F1 {score.Macro_F1:.6f}, Accuracy {score.Accuracy:.6f}, "
                     f"Log Loss {score.Log_Loss:.6f}. Sistematik kohortta {systemic.Fixed} düzelen ve "
                     f"{systemic.Regressed} bozulan ay. Gerçek geçiş ayı doğruluğu %{100 * transition.Accuracy:.2f}.")
    best = summary.Macro_F1_mean.idxmax()
    text = f"""# V14 · Zor müşteri örnek ağırlıkları

V13-S03 model ayarları, 40–42 özellikli fold listeleri, müşteri ayrımları ve preprocessing korundu. S00 kayıtlı referanstır. Her dış eğitim fold’unda kendi müşteri bazlı iç OOF tahminlerinde sekiz aydan en az altısı yanlış olan müşteriler zor kabul edildi. Fold başına {int(sizes.Hard_Customers.min())}–{int(sizes.Hard_Customers.max())} müşteri bu koşulu karşıladı. W09 ve müşteri çarpanı çarpıldı, dış eğitim örneklerinin ortalama ağırlığı 1’e getirildi.

{chr(10).join(lines)}

En yüksek ortalama fold Macro F1 **{best}** senaryosunda. Eşleştirilmiş fold farkları, sınıf duyarlılığı, validation–train log loss farkı ve zor kohorttaki net değişim birlikte değerlendirilmelidir. Kayıtlı 729 geçmiş hata müşterisi yalnız değerlendirme kohortudur. Dış CV sonuçları bağımsız test performansı olarak yorumlanmamalı.
"""
    save(OUT / "V14_Hard_Example_Reweighting_Raporu.md", text)
    return text


def figures(summary, cohorts, temporal):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(ax, name):
        ax.figure.tight_layout()
        ax.figure.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close(ax.figure)

    _, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(summary.index, summary.Delta_Macro_F1_mean, yerr=summary.Delta_Macro_F1_std,
                fmt="o", capsize=4, color="#256b89")
    ax.axhline(0, color="#4a4c4f", linewidth=.8)
    ax.set(title="V13-S03’e göre eşleştirilmiş Macro F1 farkı", ylabel="Fold ortalaması ± örnek standart sapması")
    finish(ax, "01_paired_macro_f1.png")
    selected = cohorts.loc[cohorts.Cohort.eq("Sistematik · tümü")].set_index("Scenario")
    ax = selected[["Fixed", "Regressed"]].rename(columns={"Fixed": "Düzelen", "Regressed": "Bozulan"}).plot.bar(rot=0)
    ax.set(title="729 sistematik hata müşterisinde değişim", ylabel="Ay sayısı", xlabel="")
    finish(ax, "02_systematic_corrections.png")
    sub = temporal.loc[temporal.Direction.isin(["Gerçek geçiş", "Sabit ay"])]
    ax = sub.pivot(index="Scenario", columns="Direction", values="Error_Rate").plot.bar(rot=0)
    ax.set(title="Gerçek geçiş ve sabit aylardaki hata", ylabel="OOF hata oranı", xlabel="")
    finish(ax, "03_temporal_errors.png")
