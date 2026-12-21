"""Nested feature selection and checkpointed outer evaluation for CreditInsight V13."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax
from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from . import feature_redundancy_importance as v12
from . import systematic_error_shap as v11
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, V09, require, sha, save
from ._layout import MODULE_DIR, source_key, source_sha

OUT = v11.HIST / "V13"
V12 = v11.HIST / "V12"
SCENARIOS = ("S00", "S01", "S02", "S03")
KEYS = ["Source_Row", "Customer_ID", "Month_Number", "Fold", "True_Class"]
CODES = list(TARGET.values())


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def row_digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def complete(marker, key, paths):
    try:
        record = v11.read_json(marker)
        return (record["Key"] == key and set(record["Files"]) == set(paths)
                and all(sha(path) == record["Files"][name] for name, path in paths.items()))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def commit(marker, key, paths, **extra):
    save(marker, dict(Key=key, Files={name: sha(path) for name, path in paths.items()}, **extra))


def load_context():
    ref = v11.read_json(V09 / "metadata.json")
    previous = v11.read_json(V12 / "metadata.json")
    names = ref["Features"]
    require(ref["Run_ID"] == previous["V09_Run_ID"] and names == previous["Features"]
            and len(set(names)) == 87 and sum(k.startswith("Occupation_") for k in names) == 17,
            "V09 ve V12 referans şemaları uyuşmuyor.")
    params = ref["Params"]
    require(params["n_estimators"] == 150 and params["objective"] == "multi:softprob" and params["num_class"] == 3
            and params["device"] == "cpu", "Kayıtlı V09 model ayarları farklı.")
    config = previous["Config"]
    hashes = {}
    seen = previous["Sources_SHA256"]
    for path in (V09 / "metadata.json", v11.CLEAN_METADATA, V09 / "metrics/feature_dictionary_FE01.csv"):
        v11.checked(path, seen[path.relative_to(ROOT).as_posix()], hashes)
    cv = v11.read_json(v11.checked(v11.CV_META, ref["CV_Hashes"]["fold_metadata.json"], hashes))
    index_path = v11.checked(v11.CV_META.parent / cv["Index_File"], ref["CV_Hashes"]["cv_fold_indices.npz"], hashes)
    clean_key = next(key for key in cv["Source_Files_SHA256"] if Path(key).name == v11.CLEAN_PATH.name)
    clean = pd.read_parquet(v11.checked(v11.CLEAN_PATH, cv["Source_Files_SHA256"][clean_key], hashes))
    clean = clean.set_index("Source_Row", drop=False, verify_integrity=True)
    metadata = v11.read_json(v11.CLEAN_METADATA)
    v11.checked(MODULE_DIR / "temporal_credit_features.py", ref["Temporal_Code_SHA256"], hashes)
    for path in (Path(__file__), MODULE_DIR / "feature_redundancy_importance.py",
                 MODULE_DIR / "systematic_error_shap.py", V12 / "metadata.json",
                 ROOT / "notebooks/CreditScore_Preprocessing/credit_score_features.py",
                 ROOT / "notebooks/CreditScore_Preprocessing/credit_score_imputation.py",
                 v11.CV_ROOT / "credit_insight/preprocessing/outlier_treatment.py",
                 v11.CV_ROOT / "credit_insight/preprocessing/shared_outlier_pipeline.py"):
        hashes[source_key(path)] = source_sha(path)
    fold_pipeline, rebuild, notebook_hash = v11.v09_helpers(cv, metadata)
    path = v11.NOTEBOOK_DIR / "09_XGBoost_Updated_Preprocessing.ipynb"
    require(notebook_hash == seen[path.relative_to(ROOT).as_posix()], "V09 yeniden kurma kodu değişmiş.")
    hashes[path.relative_to(ROOT).as_posix()] = notebook_hash
    with np.load(index_path, allow_pickle=False) as index:
        rows = index["source_row"]
        require(len(rows) == len(clean) == 70000 and len(set(rows)) == len(rows) and set(rows) == set(clean.index),
                "Ortak eğitim panelinin satır üyeliği farklı.")
        partitions = {fold: {split: rows[index[f"{fold}_{split}"]] for split in ("train", "val")} for fold in FOLDS}
    require(pd.Index(np.concatenate([p["val"] for p in partitions.values()])).is_unique
            and set(np.concatenate([p["val"] for p in partitions.values()])) == set(rows),
            "OOF üyeliği veya kapsamı farklı.")
    for fold, split in partitions.items():
        require(len(split["train"]) + len(split["val"]) == len(rows)
                and set(split["train"]).isdisjoint(split["val"])
                and len(set(split["train"]) | set(split["val"])) == len(rows)
                and set(clean.loc[split["train"], "Customer_ID"]).isdisjoint(clean.loc[split["val"], "Customer_ID"]),
                f"{fold} dış müşteri ayrımı geçersiz.")
    dictionary = pd.read_csv(V09 / "metrics/feature_dictionary_FE01.csv")
    return ref, config, clean, metadata["months"], partitions, fold_pipeline, rebuild, dictionary, hashes


def w09(y):
    counts = np.bincount(y, minlength=3)
    require(len(counts) == 3 and (counts > 0).all(), "W09 için eğitimde üç gerçek sınıf gerekli.")
    raw = np.sqrt(len(y) / (3 * counts))
    weights = raw / (raw @ counts / len(y))
    sample = weights[y]
    np.testing.assert_allclose(sample.mean(), 1, rtol=0, atol=1e-12)
    return sample, counts, weights


def fit_model(params, train, y, val, val_y):
    weight, counts, normalized = w09(y)
    model = xgb.XGBClassifier(**params)
    tick = perf_counter()
    model.fit(train, y, sample_weight=weight, eval_set=[(train, y), (val, val_y)], verbose=50)
    elapsed = perf_counter() - tick
    booster = model.get_booster()
    require(booster.num_boosted_rounds() == params["n_estimators"]
            and booster.feature_names == train.columns.tolist(), "XGBoost tur sayısı veya özellik sırası farklı.")
    return model, elapsed, counts, normalized


def write_model(path, model):
    temp = path.with_suffix(".tmp.json")
    model.save_model(str(temp))
    temp.replace(path)


def encode_panel(pipe, panel, rebuild, names, saved_x=None):
    _, history, prior, *_ = rebuild(pipe, panel, saved_x)
    np.testing.assert_array_equal(history.index, panel.Source_Row)
    x = saved_x if saved_x is not None else pipe.transform_cleaned(panel)
    require(len(x) == len(panel) and np.array_equal(x.index, panel.index) and x.columns.is_unique
            and not set(history.columns).intersection(x.columns), "FE01 satır/sütun hizalaması değişti.")
    merged = pd.concat([x.set_axis(panel.Source_Row), history], axis=1)
    present = [name for name in names if name in merged]
    require(len(present) >= 28 and set(history).issubset(present) and not np.isinf(merged[present].to_numpy()).any(),
            "V09/FE01 şeması geçersiz.")
    if saved_x is not None:
        require(merged.columns.tolist() == names, "Dış fold V09 özellik sırası farklı.")
    return merged[present], prior


def frame_predictions(panel, inner_fold, probs, months):
    require(probs.shape == (len(panel), 3) and np.isfinite(probs).all() and (probs >= 0).all()
            and np.allclose(probs.sum(axis=1), 1, atol=1e-6), "Geçersiz sınıf olasılıkları.")
    result = panel[["Source_Row", "Customer_ID"]].assign(
        Fold=inner_fold, Month_Number=panel.Month.map(months), True_Class=panel.Credit_Score,
        Predicted_Class=np.asarray(LABELS)[probs.argmax(axis=1)])
    result[PROB] = probs
    return result


def inner_shap(model, val, pred, names, seed, cap):
    rng = np.random.default_rng(seed)
    chosen = [
        block.iloc[rng.permutation(len(block))].drop_duplicates("Customer_ID").head(cap)
        for _, block in pred.groupby(["True_Class", "Predicted_Class"], sort=True)
    ]
    sampled = pd.concat(chosen, ignore_index=True)
    data = xgb.DMatrix(val.loc[sampled.Source_Row], nthread=4)
    margin = model.predict(data, output_margin=True, strict_shape=True).astype(float)
    shap = model.predict(data, pred_contribs=True, strict_shape=True, approx_contribs=False).astype(float)
    require(shap.shape == (len(sampled), 3, len(names) + 1), "İç SHAP sınıf/özellik şeması farklı.")
    np.testing.assert_allclose(shap.sum(axis=-1), margin, atol=2e-4, rtol=1e-5)
    probs = softmax(margin, axis=1)
    np.testing.assert_allclose(probs, sampled[PROB], atol=2e-6, rtol=1e-5)
    row = np.arange(len(sampled))
    truth = sampled.True_Class.map(TARGET).to_numpy()
    winner = sampled.Predicted_Class.map(TARGET).to_numpy()
    probs[row, truth] = -1
    rival = np.where(truth == winner, probs.argmax(axis=1), truth)
    differential = shap[row, winner] - shap[row, rival]
    np.testing.assert_allclose(differential.sum(axis=1), margin[row, winner] - margin[row, rival], atol=3e-4, rtol=1e-5)
    return sampled[["Fold", "True_Class"]].join(pd.DataFrame(differential[:, :-1], columns=names))


def inner_artifacts(folder, key, fold, panel, fit_idx, eval_idx, params, names, months, template, rebuild, seed, cap):
    from sklearn.base import clone

    folder.mkdir(parents=True, exist_ok=True)
    paths = {name: folder / path for name, path in {
        "model": "model.json", "features": "validation_features.parquet", "predictions": "predictions.parquet",
        "audit": "fit_audit.json",
    }.items()}
    fit_marker = folder / "fit_complete.json"
    train = panel.iloc[fit_idx].reset_index(drop=True)
    val = panel.iloc[eval_idx].reset_index(drop=True)
    require(set(train.Customer_ID).isdisjoint(val.Customer_ID) and train.Source_Row.is_unique and val.Source_Row.is_unique,
            "İç fold müşteri ayrımı geçersiz.")
    if not complete(fit_marker, key, paths):
        print(f"{folder.parent.name}/{fold} · iç preprocessing ve XGBoost", flush=True)
        pipe = clone(template).fit_cleaned(train)
        audit = pipe.outliers_.metadata()
        require(audit["Policy"] == template.outliers_.metadata()["Policy"]
                and audit["Fit_Source_SHA256"] == row_digest(train.Source_Row),
                "Uç değer fit kapsamı iç eğitimle uyuşmuyor.")
        train_x, _ = encode_panel(pipe, train, rebuild, names)
        val_x, _ = encode_panel(pipe, val, rebuild, names)
        require(train_x.columns.equals(val_x.columns), "İç fold eğitim/validation şeması farklı.")
        # Keep a canonical interface. A column dropped by the fitted inner pipeline is constant in both matrices.
        x = train_x.reindex(columns=names, fill_value=0)
        v = val_x.reindex(columns=names, fill_value=0)
        model, elapsed, counts, weights = fit_model(params, x, train.Credit_Score.map(TARGET).to_numpy(),
                                                     v, val.Credit_Score.map(TARGET).to_numpy())
        probs = model.get_booster().inplace_predict(v.to_numpy(dtype=np.float32))
        write_model(paths["model"], model)
        save(paths["features"], v.rename_axis("Source_Row").reset_index())
        save(paths["predictions"], frame_predictions(val, fold, probs, months))
        save(paths["audit"], dict(Fit_Source_SHA256=row_digest(train.Source_Row), Val_Source_SHA256=row_digest(val.Source_Row),
                                  Fit_Customers=int(train.Customer_ID.nunique()), Val_Customers=int(val.Customer_ID.nunique()),
                                  Present=train_x.columns.tolist(), Counts=counts.tolist(), Weights=weights.tolist(),
                                  Outlier=audit, Train_Seconds=elapsed))
        commit(fit_marker, key, paths)
    pred = pd.read_parquet(paths["predictions"])
    expected = val[["Source_Row", "Customer_ID"]].assign(Month_Number=val.Month.map(months), True_Class=val.Credit_Score)
    pd.testing.assert_frame_equal(pred[expected.columns], expected, check_dtype=False)
    matrix = pd.read_parquet(paths["features"]).set_index("Source_Row", verify_integrity=True)
    audit = v11.read_json(paths["audit"])
    require(matrix.columns.tolist() == names and pred.Fold.eq(fold).all()
            and audit["Fit_Source_SHA256"] == row_digest(train.Source_Row), "İç fold önbellek şeması farklı.")
    np.testing.assert_array_equal(matrix.index, pred.Source_Row)
    model = xgb.Booster(params={"device": "cpu", "nthread": 4})
    model.load_model(paths["model"])
    require(model.feature_names == names and model.num_boosted_rounds() == 150, "İç model şeması farklı.")
    shap_path = {"shap": folder / "shap_contrasts.parquet"}
    marker = folder / "shap_complete.json"
    shap_key = fingerprint([key, sha(paths["model"]), sha(paths["predictions"]), sha(paths["features"]), seed, cap])
    if not complete(marker, shap_key, shap_path):
        contrasts = inner_shap(model, matrix, pred, names, seed, cap)
        save(shap_path["shap"], contrasts)
        commit(marker, shap_key, shap_path)
    return matrix, pred, model, pd.read_parquet(shap_path["shap"]), audit


def select_inner(folder, key, panel, params, names, months, template, rebuild, dictionary, config, cap):
    folder.mkdir(parents=True, exist_ok=True)
    paths = {name: folder / path for name, path in {
        "selection": "selection.json", "evidence": "selection_evidence.csv", "permutation": "permutation_summary.csv",
        "audit": "inner_folds.csv",
    }.items()}
    marker = folder / "selection_complete.json"
    if complete(marker, key, paths):
        print(f"{folder.name} · S02/S03 seçim önbelleği kullanıldı", flush=True)
        return v11.read_json(paths["selection"])
    panel = panel.reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=len(FOLDS), shuffle=True, random_state=config["seed"])
    matrices, correlations, predictions, models, contrasts, audits = [], [], [], {}, [], []
    splits = splitter.split(panel, panel.Credit_Score, panel.Customer_ID)
    for j, (fold, (tr, va)) in enumerate(zip(FOLDS, splits, strict=True)):
        inner_key = fingerprint([key, fold, row_digest(panel.iloc[tr].Source_Row), row_digest(panel.iloc[va].Source_Row)])
        matrix, pred, model, shap, audit = inner_artifacts(folder / fold, inner_key, fold, panel, tr, va,
                                                          params, names, months, template, rebuild,
                                                          config["seed"] + j, cap)
        matrices.append(matrix)
        correlations.append(matrix.reindex(columns=audit["Present"]).reindex(columns=names))
        predictions.append(pred)
        models[fold] = model
        contrasts.append(shap)
        audits.append(dict(Inner_Fold=fold, **{k: audit[k] for k in ("Fit_Source_SHA256", "Val_Source_SHA256",
                           "Fit_Customers", "Val_Customers", "Train_Seconds")},
                           Present_Features=len(audit["Present"]), SHAP_Rows=len(shap),
                           Missing_Features=" | ".join(name for name in names if name not in audit["Present"])))
    oof = pd.concat(predictions, ignore_index=True)
    require(oof.Source_Row.is_unique and set(oof.Source_Row) == set(panel.Source_Row)
            and oof.groupby("Customer_ID").Fold.nunique().eq(1).all(), "İç OOF yalnız dış eğitim müşterilerini kapsamalı.")
    matrix = pd.concat(matrices, verify_integrity=True).loc[oof.Source_Row]
    corr_x = pd.concat(correlations, verify_integrity=True).loc[oof.Source_Row]
    _, groups, _ = v12.similarity(corr_x, dictionary, config["correlation"], config["min_pair_rows"])
    _, importance = v12.gain_and_shap(models, pd.concat(contrasts, ignore_index=True), names)
    _, fold_means, summary, _ = v12.permutation(oof, matrix, models, groups, config["seed"],
                                                  config["customers_per_fold"], config["repeats"])
    evidence, _ = v12.select_candidates(importance, summary, fold_means, groups, config["macro_limit"], config["recall_limit"])
    unavailable = corr_x.columns[corr_x.isna().all()].union(
        [name for name in names if any(name not in part.columns or part[name].isna().all() for part in correlations)])
    # Protect columns with incomplete inner evidence rather than interpreting zero-filled inputs as low importance.
    guarded = evidence.Feature.isin(unavailable)
    evidence.loc[guarded, ["Conservative_Remove", "Aggressive_Remove"]] = False
    evidence.loc[guarded, "Decision"] = "Koru"
    evidence.loc[guarded, "Reason"] = "En az bir iç validation panelinde gözlenebilir ölçüm yok"
    evidence["Reason"] = evidence.Reason.str.replace("V11 katkısında", "iç OOF SHAP katkısında", regex=False)
    selection = {}
    for scenario, prefix in (("S02", "Conservative"), ("S03", "Aggressive")):
        remove = set(evidence.loc[evidence[f"{prefix}_Remove"], "Feature"])
        selection[scenario] = {"Retained": [name for name in names if name not in remove],
                               "Removed": [name for name in names if name in remove]}
    require(set(selection["S03"]["Retained"]).issubset(selection["S02"]["Retained"]),
            "S03 özellikleri S02 alt kümesi olmalı.")
    save(paths["selection"], selection)
    save(paths["evidence"], evidence)
    save(paths["permutation"], summary)
    save(paths["audit"], pd.DataFrame(audits))
    commit(marker, key, paths)
    return selection

def score_predictions(y, p):
    predicted = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=CODES, zero_division=0)
    return (dict(Accuracy=accuracy_score(y, predicted), Macro_F1=f1_score(y, predicted, labels=CODES, average="macro",
                                                                         zero_division=0),
                 Log_Loss=log_loss(y, p, labels=CODES)),
            pd.DataFrame(dict(Class=LABELS, Precision=precision, Recall=recall, F1=f1, Support=support)))


def output_paths(scenario, fold):
    return {name: OUT / path for name, path in {
        "model": f"models/{scenario}/{fold}.json",
        "metrics": f"metrics/{scenario}_{fold}.csv",
        "classes": f"metrics/{scenario}_{fold}_classes.csv",
        "predictions": f"predictions/{scenario}/{fold}.parquet",
        "log": f"training_logs/{scenario}_{fold}.csv",
        "weights": f"training_logs/{scenario}_{fold}_weights.json",
    }.items()}


def outer_matrices(fold, partition, clean, months, ref, template, rebuild):
    result = {}
    for split, rows in partition.items():
        dir_path = v11.CV_DIR / fold
        tables = {}
        for suffix in ("X", "y", "groups"):
            filename = f"{split}_{suffix}.parquet"
            path = v11.checked(dir_path / filename, ref["CV_Hashes"][f"{fold}/{filename}"], {})
            tables[suffix] = pd.read_parquet(path)
        panel = clean.loc[rows].reset_index(drop=True)
        np.testing.assert_array_equal(tables["groups"].Source_Row, rows)
        np.testing.assert_array_equal(tables["y"].Source_Row, rows)
        np.testing.assert_array_equal(tables["groups"].Customer_ID, panel.Customer_ID)
        np.testing.assert_array_equal(tables["y"].Credit_Score, panel.Credit_Score.map(TARGET))
        x, prior = encode_panel(template, panel, rebuild, ref["Features"], tables["X"])
        np.testing.assert_array_equal(prior.History_Count, panel.Month.map(months) - 1)
        result[split] = (x, panel, tables["y"].Credit_Score.to_numpy())
    return result


def fit_outer(scenario, fold, features, params, matrices, months, key, reference_weights):
    paths = output_paths(scenario, fold)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    (xt, train, yt), (xv, val, yv) = matrices["train"], matrices["val"]
    xt, xv = xt[features], xv[features]
    _, counts, weights = w09(yt)
    weights_ref = reference_weights.loc[fold, :].set_index("Class").loc[LABELS]
    np.testing.assert_array_equal(counts, weights_ref.Train_Count)
    np.testing.assert_allclose(weights, weights_ref.Normalized_Weight, atol=1e-12, rtol=0)
    print(f"{scenario}/{fold} · {len(features)} özellik, {params['n_estimators']} tur", flush=True)
    model, elapsed, counts, weights = fit_model(params, xt, yt, xv, yv)
    trees = model.get_booster().get_dump(dump_format="json")
    require(len(trees) == params["n_estimators"] * len(LABELS), "Beklenen ağaç sayısı farklı.")
    write_model(paths["model"], model)
    cost = dict(Train_Seconds=elapsed, Features=len(features), Trees=len(trees),
                Leaves=sum(tree.count('"leaf"') for tree in trees), Bytes=paths["model"].stat().st_size)
    rows, classes = [], []
    logs = model.evals_result()
    require(all(len(logs[key]["mlogloss"]) == params["n_estimators"] for key in ("validation_0", "validation_1")),
            "Eğitim logu tur sayısı farklı.")
    for j, (split, panel, x, y) in enumerate((("train", train, xt, yt), ("val", val, xv, yv))):
        tick = perf_counter()
        p = model.predict_proba(x)
        duration = perf_counter() - tick
        pred = frame_predictions(panel, fold, p, months)
        metrics, per_class = score_predictions(y, p)
        np.testing.assert_allclose(metrics["Log_Loss"], logs[f"validation_{j}"]["mlogloss"][-1], atol=2e-6, rtol=1e-6)
        rows.append(dict(Scenario=scenario, Fold=fold, Split=split, Predict_Seconds=duration, **cost, **metrics))
        classes.append(per_class.assign(Scenario=scenario, Fold=fold, Split=split))
        if split == "val":
            save(paths["predictions"], pred.assign(Scenario=scenario))
    save(paths["metrics"], pd.DataFrame(rows))
    save(paths["classes"], pd.concat(classes, ignore_index=True))
    save(paths["log"], pd.DataFrame(dict(Round=range(1, params["n_estimators"] + 1),
                                        Train_Log_Loss=logs["validation_0"]["mlogloss"],
                                        Validation_Log_Loss=logs["validation_1"]["mlogloss"])))
    save(paths["weights"], dict(Classes=LABELS, Counts=counts.tolist(), Weights=weights.tolist()))
    commit(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, paths, Features=features)


def run(shap_cap=24):
    require(shap_cap >= 1, "İç SHAP örneklem üst sınırı pozitif olmalı.")
    ref, config, clean, months, splits, fold_pipeline, rebuild, dictionary, hashes = load_context()
    names, params = ref["Features"], ref["Params"]
    weights_file = V09 / "fold_class_weights.csv"
    hashes[source_key(weights_file)] = source_sha(weights_file)
    weights = pd.read_csv(weights_file).set_index("Fold")
    run_key = fingerprint(dict(Protocol="V13-nested-v1", V09_Run=ref["Run_ID"], Params=params, Config=config,
                               SHAP_Cap=shap_cap, Sources=hashes, XGBoost=xgb.__version__, Sklearn=sklearn_version,
                               NumPy=np.__version__, Pandas=pd.__version__))
    feature_dir = OUT / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold, partition in splits.items():
        panel = clean.loc[partition["train"]]
        pipe_path = v11.CV_DIR / fold / "preprocessing_pipeline.joblib"
        v11.checked(pipe_path, ref["Pipeline_SHA256"][fold], {})
        template, _ = fold_pipeline(fold)
        select_key = fingerprint([run_key, fold, row_digest(panel.Source_Row), sha(pipe_path)])
        selected = select_inner(OUT / "selection_cache" / fold, select_key, panel, params, names, months,
                                template, rebuild, dictionary, config, shap_cap)
        s01 = [name for name in names if not name.startswith("Occupation_")]
        require(len(s01) == 70, "S01 tam 70 özellik gerektirir.")
        keep = {"S00": names, "S01": s01, **{s: v["Retained"] for s, v in selected.items()}}
        pending = []
        for scenario in SCENARIOS:
            features = keep[scenario]
            kept = set(features)
            require(features == [n for n in names if n in kept] and bool(features), "Seçim sırası veya kapsamı bozuk.")
            removed = [name for name in names if name not in kept]
            save(feature_dir / f"{scenario}_{fold}.json", dict(Scenario=scenario, Fold=fold,
                 Retained=features, Removed=removed, Selection_Key=select_key if scenario in selected else None))
            rows.extend(dict(Scenario=scenario, Fold=fold, Feature=name, Retained=name in kept) for name in names)
            if scenario != "S00":
                key = fingerprint([select_key if scenario in selected else run_key, scenario, fold,
                                   ref["Pipeline_SHA256"][fold], features, row_digest(partition["val"])])
                if complete(OUT / "training_logs" / f"{scenario}_{fold}_complete.json", key, output_paths(scenario, fold)):
                    print(f"{scenario}/{fold} · kayıtlı model ve tahminler kullanıldı", flush=True)
                else:
                    pending.append((scenario, features, key))
        if pending:
            matrices = outer_matrices(fold, partition, clean, months, ref, template, rebuild)
            for scenario, features, key in pending:
                fit_outer(scenario, fold, features, params, matrices, months, key, weights)
    save(feature_dir / "fold_feature_lists.csv", pd.DataFrame(rows))
    return evaluate(run_key, ref, config, shap_cap, hashes)


def reference_results(ref, outer):
    metrics, classes, model_refs = [], [], []
    for fold in FOLDS:
        marker = v11.read_json(V09 / f"training_logs/{fold}_completed.json")
        require(marker["Run_ID"] == ref["Run_ID"], f"V09/{fold} checkpoint farklı çalıştırmaya ait.")
        path = V09 / f"models/{fold}.json"
        for kind, filepath in {
            "model": path, "metrics": V09 / f"metrics/{fold}_metrics.csv",
            "classes": V09 / f"metrics/{fold}_classes.csv", "predictions": V09 / f"predictions/{fold}_val.parquet",
        }.items():
            v11.checked(filepath, marker["Files"][kind], {})
        fold_pred = pd.read_parquet(V09 / f"predictions/{fold}_val.parquet")
        cols = ["Source_Row", "Customer_ID", "Fold", "True_Class", "Predicted_Class", *PROB]
        frozen = outer.set_index("Source_Row", drop=False).loc[fold_pred.Source_Row, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(frozen, fold_pred[cols], check_exact=True)
        scores = pd.read_csv(V09 / f"metrics/{fold}_metrics.csv")
        metrics.append(scores.assign(Scenario="S00", Features=87, Bytes=path.stat().st_size))
        classes.append(pd.read_csv(V09 / f"metrics/{fold}_classes.csv").assign(Scenario="S00"))
        model_refs.append(dict(Fold=fold, Path=path.relative_to(ROOT).as_posix(), SHA256=marker["Files"]["model"]))
    return pd.concat(metrics, ignore_index=True), pd.concat(classes, ignore_index=True), model_refs


def compare_predictions(baseline, frame, customers, scenario):
    pd.testing.assert_frame_equal(baseline[KEYS], frame[KEYS], check_dtype=False)
    frame = frame.copy()
    require(frame.Source_Row.is_unique and len(frame) == 70000, f"{scenario} birleşik OOF kapsamı farklı.")
    frame["Anonymous_Customer"] = baseline.Anonymous_Customer.to_numpy()
    frame["Cohort"] = frame.Anonymous_Customer.map(customers.Cohort)
    frame["Label_Stability"] = np.where(frame.Anonymous_Customer.map(customers.True_Changes).eq(0), "Sabit", "Değişken")
    frame["V09_Predicted_Class"] = baseline.Predicted_Class.to_numpy()
    frame["Correct"] = frame.Predicted_Class.eq(frame.True_Class)
    was_correct = frame.V09_Predicted_Class.eq(frame.True_Class)
    frame["Fixed"] = ~was_correct & frame.Correct
    frame["Regressed"] = was_correct & ~frame.Correct
    frame["Scenario"] = scenario
    ordered = frame.sort_values(["Anonymous_Customer", "Month_Number"]).copy()
    previous = ordered.groupby("Anonymous_Customer")[["True_Class", "Predicted_Class"]].shift()
    ordered["Previous_True"] = previous.True_Class
    ordered["Transition"] = ordered.Previous_True.ne(ordered.True_Class)
    ordered["Predicted_Transition"] = previous.Predicted_Class.ne(ordered.Predicted_Class)
    ordered["Exact_Transition"] = ordered.Transition & previous.Predicted_Class.eq(ordered.Previous_True) & ordered.Correct
    timeline = ordered.loc[ordered.Month_Number.gt(1)].copy()
    timeline["Direction"] = np.where(timeline.Transition, timeline.Previous_True + " → " + timeline.True_Class, "Sabit ay")
    return frame, timeline


def special_scores(frame, timeline, scenario):
    cohorts, transitions = [], []
    populations = [("Tümü", frame)]
    for label in ("Sabit", "Değişken"):
        populations.append((label, frame.loc[frame.Label_Stability.eq(label)]))
    sys = frame.loc[frame.Cohort.ne(v11.GROUPS[2])]
    require(sys.Anonymous_Customer.nunique() == 729 and len(sys) == 5832, "Sistematik kohort kapsamı farklı.")
    populations.append(("Sistematik · tümü", sys))
    for label in ("Sabit", "Değişken"):
        populations.append((f"Sistematik · {label.lower()}", sys.loc[sys.Label_Stability.eq(label)]))
    for name, data in populations:
        stats, _ = score_predictions(data.True_Class.map(TARGET), data[PROB].to_numpy())
        months = data.groupby("Anonymous_Customer").Correct.sum()
        cohorts.append(dict(Scenario=scenario, Cohort=name, Customers=len(months), Rows=len(data),
                            Mean_Wrong_Months=(8 - months).mean(), All_8_Correct=int(months.eq(8).sum()),
                            Fixed=int(data.Fixed.sum()), Regressed=int(data.Regressed.sum()), **stats))
    require(len(timeline) == 61250, "Aylık geçiş kapsamı farklı.")
    for name, rows in [("Gerçek geçiş", timeline.loc[timeline.Transition]), *timeline.groupby("Direction")]:
        transitions.append(dict(Scenario=scenario, Direction=name, Rows=len(rows),
                                Accuracy=rows.Correct.mean(), Error_Rate=1 - rows.Correct.mean(),
                                Predicted_Transitions=int(rows.Predicted_Transition.sum()),
                                Exact_Transitions=int(rows.Exact_Transition.sum()),
                                Exact_Transition_Rate=rows.Exact_Transition.mean() if rows.Transition.all() else np.nan,
                                Fixed=int(rows.Fixed.sum()), Regressed=int(rows.Regressed.sum())))
    return cohorts, transitions


def evaluate(run_key, ref, config, shap_cap, hashes):
    _, original, customers, cohort_hashes = v11.read_reference()
    baseline = original.sort_values("Source_Row").reset_index(drop=True)
    base_fold, base_classes, model_refs = reference_results(ref, baseline)
    save(OUT / "models" / "S00_reference.json", model_refs)
    fold_metrics, fold_classes = [base_fold], [base_classes]
    pooled, pooled_classes, populations, transitions, changes = [], [], [], [], []
    for scenario in SCENARIOS:
        if scenario == "S00":
            frame = baseline
        else:
            paths = [output_paths(scenario, fold) for fold in FOLDS]
            frame = pd.concat([pd.read_parquet(p["predictions"]) for p in paths]).sort_values("Source_Row").reset_index(drop=True)
            fold_metrics.extend(pd.read_csv(p["metrics"]) for p in paths)
            fold_classes.extend(pd.read_csv(p["classes"]) for p in paths)
        comparison, timeline = compare_predictions(baseline, frame, customers, scenario)
        stats, by_class = score_predictions(comparison.True_Class.map(TARGET), comparison[PROB].to_numpy())
        pooled.append(dict(Scenario=scenario, **stats))
        pooled_classes.append(by_class.assign(Scenario=scenario))
        cohort_stats, time_stats = special_scores(comparison, timeline, scenario)
        populations.extend(cohort_stats)
        transitions.extend(time_stats)
        pair = comparison.groupby(["Fold", "True_Class"], sort=True).agg(
            Rows=("Source_Row", "size"), Fixed=("Fixed", "sum"), Regressed=("Regressed", "sum")).reset_index()
        changes.append(pair.assign(Scenario=scenario, Net=pair.Fixed - pair.Regressed))
        destination = OUT / "predictions" / scenario
        destination.mkdir(parents=True, exist_ok=True)
        columns = KEYS + ["Scenario", "Predicted_Class", *PROB, "Anonymous_Customer", "Cohort", "Label_Stability",
                          "V09_Predicted_Class", "Fixed", "Regressed"]
        save(destination / "oof.parquet", comparison[columns])
    fold = pd.concat(fold_metrics, ignore_index=True)
    val = fold.loc[fold.Split.eq("val")].copy()
    training = fold.loc[fold.Split.eq("train"), ["Scenario", "Fold", "Log_Loss"]]
    val = val.merge(training.rename(columns={"Log_Loss": "Train_Log_Loss"}), on=["Scenario", "Fold"], validate="one_to_one")
    val["Log_Loss_Gap"] = val.Log_Loss - val.Train_Log_Loss
    base = val.loc[val.Scenario.eq("S00")].set_index("Fold")
    for metric in ("Macro_F1", "Accuracy", "Log_Loss_Gap"):
        val[f"Delta_{metric}"] = val[metric] - val.Fold.map(base[metric])
    summary = val.groupby("Scenario")[["Macro_F1", "Accuracy", "Delta_Macro_F1", "Delta_Accuracy", "Log_Loss_Gap",
                                          "Features", "Train_Seconds", "Trees", "Leaves", "Bytes"]].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(key) for key in summary.columns]
    pooled = pd.DataFrame(pooled)
    populations = pd.DataFrame(populations)
    transitions = pd.DataFrame(transitions)
    by_class = pd.concat(fold_classes, ignore_index=True)
    class_summary = by_class.loc[by_class.Split.eq("val")].groupby(["Scenario", "Class"])[["Precision", "Recall", "F1"]].agg(["mean", "std"])
    class_summary.columns = ["_".join(key) for key in class_summary.columns]
    outputs = {"fold_metrics": fold, "fold_comparison": val, "fold_summary": summary.reset_index(),
               "fold_class_metrics": by_class, "class_summary": class_summary.reset_index(),
               "oof_metrics": pooled, "oof_class_metrics": pd.concat(pooled_classes, ignore_index=True),
               "corrections_by_fold_class": pd.concat(changes, ignore_index=True), "cohort_metrics": populations,
               "temporal_transition_metrics": transitions}
    for name, table in outputs.items():
        save(OUT / "metrics" / f"{name}.csv", table)
    save(OUT / "metadata.json", dict(Run_Key=run_key, V09_Run_ID=ref["Run_ID"], XGBoost_Params=ref["Params"],
         Selection_Config=config, Inner_Folds=5, Outer_Folds=5, Inner_SHAP_Max_Customers_Per_Direction=shap_cap,
         Outer_Training_Fits=15, Feature_Selection_Fits=25, W09="sqrt_balanced normalized to mean 1",
         OOF_Rows_Per_Scenario=70000, Sources_SHA256={**hashes, **cohort_hashes}))
    report = write_report(summary, pooled, populations, transitions)
    figures(summary, populations, transitions)
    return outputs, report


def write_report(summary, pooled, populations, transitions):
    reference = pd.read_csv(V12 / "feature_selection_candidates.csv")
    counts = [int((~reference[f"{rule}_Remove"]).sum()) for rule in ("Conservative", "Aggressive")]
    best = summary.Macro_F1_mean.idxmax()
    rows = []
    for scenario, row in summary.iterrows():
        sys = populations.loc[populations.Scenario.eq(scenario) & populations.Cohort.eq("Sistematik · tümü")].iloc[0]
        temporal = transitions.loc[transitions.Scenario.eq(scenario) & transitions.Direction.eq("Gerçek geçiş")].iloc[0]
        oof = pooled.loc[pooled.Scenario.eq(scenario)].iloc[0]
        rows.append(f"- **{scenario}** · {int(row.Features_min)}–{int(row.Features_max)} özellik, fold Macro F1 "
                    f"{row.Macro_F1_mean:.5f} ± {row.Macro_F1_std:.5f}, OOF Macro F1 {oof.Macro_F1:.5f} ve "
                    f"Accuracy {oof.Accuracy:.5f}. Sistematik kohort doğruluğu %{100 * sys.Accuracy:.2f}, "
                    f"gerçek geçiş ayı doğruluğu %{100 * temporal.Accuracy:.2f}.")
    text = f"""# V13 · İç CV ile özellik seçimi

S00 için 87 özellikli V09 modeli ve kayıtlı sonuçlar kullanıldı. S01 dış fold’ların her birinde 17 Occupation sütununu çıkardı. S02/S03, her dış eğitim bölümü içinde beş müşteri fold’uyla öğrenilen ortak kanıta dayanır. V12’nin keşifsel sayıları sırasıyla {counts[0]} ve {counts[1]} idi. Gerçek özellik sayıları V13’te fold’a göre değişebilir.

{chr(10).join(rows)}

En yüksek fold Macro F1 ortalaması **{best}** senaryosunda. Eşleştirilmiş fold farkı, sınıf etkileri ve karmaşıklık ayrı değerlendirilmelidir. S00 süreleri önceki çalıştırmadan gelir. Yeni dış eğitim sürelerine iç özellik seçimi dahil değildir; iç fit süreleri seçim denetim tablolarında bulunur.

Geçiş doğruluğu gerçek sınıfı değişen ayda mevcut sınıfın doğru tahmin edilmesini ölçer. Tam yön eşleşmesi önceki ve mevcut sınıfın ikisinin de doğru olmasını gerektirir. 729 müşterinin sistematik hata kohortu önceki V07/V08 sonuçlarından tanımlanmıştır. Dış CV sonuçları bağımsız test performansı olarak yorumlanmamalı.
"""
    save(OUT / "V13_Feature_Selection_Raporu.md", text)
    return text


def figures(summary, cohorts, transitions):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(summary.index, summary.Macro_F1_mean, yerr=summary.Macro_F1_std, fmt="o", capsize=4, color="#256b89")
    ax.set(title="Dış fold Macro F1 ve özellik sayısı", ylabel="Ortalama ± örnek standart sapması")
    ax.set_xticks(range(len(summary)), [f"{s}\n{int(r.Features_min)}–{int(r.Features_max)} özellik" for s, r in summary.iterrows()])
    finish(fig, "01_macro_f1.png")

    cohort_view = cohorts.loc[cohorts.Cohort.isin(["Sistematik · tümü", "Sabit", "Değişken"])]
    ax = cohort_view.pivot(index="Scenario", columns="Cohort", values="Accuracy").plot.bar(figsize=(8, 4), rot=0)
    ax.set(title="Sistematik hata kohortu ve etiket istikrarı", ylabel="OOF doğruluğu", xlabel="")
    finish(ax.figure, "02_customer_cohorts.png")

    temporal = transitions.loc[transitions.Direction.isin(["Gerçek geçiş", "Sabit ay"])]
    ax = temporal.pivot(index="Scenario", columns="Direction", values="Error_Rate").plot.bar(figsize=(8, 4), rot=0)
    ax.set(title="Aylık etiket geçişlerinde hata oranı", ylabel="OOF hata oranı", xlabel="")
    finish(ax.figure, "03_temporal_transitions.png")
