"""V16 bounded, resumable TPE search on the frozen V13-S04 OOF folds."""
from pathlib import Path
from shutil import copyfile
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
from .systematic_error_shap import FOLDS, PROB, ROOT, require, save, sha
from ._layout import source_key, source_sha

OUT = v11.HIST / "V16"
FIXED = v14.V13 / "fixed_features"
REFERENCE = "V13-S04"
SCORES = ["Macro_F1", "Accuracy", "Log_Loss"]
SPACE = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.035, 0.05, 0.07],
    "n_estimators": [100, 125, 150, 175, 200, 225],
    "min_child_weight": [20, 35, 50, 65, 80],
    "reg_alpha": [0, 0.03, 0.10, 0.30, 0.70],
    "reg_lambda": [0.5, 1, 2, 4],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
}


def source_paths(fold):
    folder = FIXED / "S04"
    return dict(model=folder / f"{fold}_model.json", metrics=folder / f"{fold}_metrics.csv",
                classes=folder / f"{fold}_classes.csv", predictions=folder / f"{fold}_predictions.parquet")


def load_reference(context):
    ref, _, _, _, folds, _, _, _, hashes = context
    meta_path = FIXED / "metadata.json"
    fixed = v11.read_json(meta_path)
    v13meta = v11.read_json(v14.V13 / "metadata.json")
    features_path = FIXED / "S04/feature_names.json"
    record = v11.read_json(features_path)
    features = record["Features"]
    require(fixed["Reference_Run_Key"] == v13meta["Run_Key"] and fixed["Weighting"] == "W09"
            and fixed["Params"] == v13meta["XGBoost_Params"] == ref["Params"]
            and record["Scenario"] == "S04" and record["Count"] == len(set(features)) == 39
            and features == fixed["Features"]["S04"] == [name for name in ref["Features"] if name in features],
            "V13-S04 özellik sırası, W09 veya model konfigürasyonu uyuşmuyor.")
    for name, digest in hashes.items():
        if name.startswith(("data/", "outputs/CreditScore_Preprocessing/")) or name.endswith((
                "credit_score_features.py", "credit_score_imputation.py", "temporal_credit_features.py",
                "09_XGBoost_Updated_Preprocessing.ipynb")):
            require(fixed["Sources_SHA256"].get(name) == digest, f"V13-S04 preprocessing kaynağı farklı: {name}")
    weights_reference = v14.reference_setup(v13meta, ref, folds)
    archive = {}
    for fold in FOLDS:
        marker = FIXED / "S04" / f"{fold}_complete.json"
        proof = v11.read_json(marker)
        paths = source_paths(fold)
        require(complete(marker, proof["Key"], paths) and proof["Features"] == features,
                f"V13-S04/{fold} arşivi doğrulanamadı.")
        booster = xgb.Booster(params={"nthread": 4})
        booster.load_model(paths["model"])
        require(booster.feature_names == features and booster.num_boosted_rounds() == fixed["Params"]["n_estimators"],
                f"V13-S04/{fold} model şeması veya tur sayısı farklı.")
        hashes[source_key(marker)] = source_sha(marker)
        weights_path = weights_reference[fold]["Paths"]["weights"]
        hashes[source_key(weights_path)] = source_sha(weights_path)
        archive[fold] = paths
    for path in (meta_path, features_path, v14.V13 / "metadata.json", Path(__file__)):
        hashes[source_key(path)] = source_sha(path)
    return fixed, features, archive, weights_reference, hashes


def fold_paths(folder, fold):
    return dict(model=folder / f"{fold}_model.json", metrics=folder / f"{fold}_metrics.csv",
                classes=folder / f"{fold}_classes.csv", predictions=folder / f"{fold}_predictions.parquet")


def model_size(booster):
    trees = booster.get_dump(dump_format="json")
    return dict(Trees=len(trees), Leaves=sum(tree.count('"leaf"') for tree in trees))


def cache_fold(folder, key, fold, params, features, fold_data, months):
    result = fold_paths(folder, fold)
    marker = folder / f"{fold}_complete.json"
    if complete(marker, key, result):
        return result
    xt, yt, xv, yv, val, w09 = fold_data
    model = xgb.XGBClassifier(**params)
    tick = perf_counter()
    model.fit(xt, yt, sample_weight=w09, verbose=False)
    duration = perf_counter() - tick
    booster = model.get_booster()
    require(booster.feature_names == features and booster.num_boosted_rounds() == params["n_estimators"]
            and np.array_equal(model.classes_, v13.CODES), f"{fold} model şeması, tur sayısı veya sınıf sırası geçersiz.")
    v13.write_model(result["model"], model)
    complexity = model_size(booster)
    require(complexity["Trees"] == len(v11.LABELS) * params["n_estimators"], f"{fold} ağaç sayısı farklı.")
    metrics, classes = [], []
    for split, x, y in (("train", xt, yt), ("val", xv, yv)):
        probabilities = model.predict_proba(x)
        scores, per_class = v13.score_predictions(y, probabilities)
        metrics.append(dict(Fold=fold, Split=split, Features=len(features), Train_Seconds=duration, **complexity, **scores))
        classes.append(per_class.assign(Fold=fold, Split=split))
        if split == "val":
            save(result["predictions"], v13.frame_predictions(val, fold, probabilities, months))
    save(result["metrics"], pd.DataFrame(metrics))
    save(result["classes"], pd.concat(classes, ignore_index=True))
    commit(marker, key, result, Features=features)
    return result


def matrices_once(context, features, weights_reference):
    ref, _, clean, months, folds, fold_pipeline, rebuild, _, _ = context
    data = {}
    for fold in FOLDS:
        v11.checked(v11.CV_DIR / fold / "preprocessing_pipeline.joblib", ref["Pipeline_SHA256"][fold], {})
        pipe, _ = fold_pipeline(fold)
        matrices = v13.outer_matrices(fold, folds[fold], clean, months, ref, pipe, rebuild)
        (xt, train, yt), (xv, val, yv) = matrices["train"], matrices["val"]
        require(set(train.Customer_ID).isdisjoint(val.Customer_ID), f"{fold} eğitim ve validation müşterileri kesişiyor.")
        weights, counts, normalized = v13.w09(yt)
        stored = v11.read_json(weights_reference[fold]["Paths"]["weights"])
        require(stored["Classes"] == v11.LABELS, "Arşiv W09 sınıf sırası farklı.")
        np.testing.assert_array_equal(counts, stored["Counts"])
        np.testing.assert_allclose(normalized, stored["Weights"], rtol=0, atol=1e-12)
        data[fold] = (xt.loc[:, features], yt, xv.loc[:, features], yv, val, weights)
    return data


def search(context, features, archive, weights_reference, base_params, run_key, seed, budget, optuna):
    """Use one SQLite worker. Count completed trials and retain content-addressed fold checkpoints."""
    state = optuna.trial.TrialState
    tpe = optuna.samplers.TPESampler
    study = optuna.create_study(direction="maximize", study_name=f"V16_{run_key[:16]}",
                                storage=f"sqlite:///{(OUT / 'optuna.sqlite3').as_posix()}",
                                sampler=tpe(seed=seed), load_if_exists=True)
    old = study.user_attrs.get("Run_Key", run_key)
    require(old == run_key, "V16 study anahtarı değişmiş.")
    study.set_user_attr("Run_Key", run_key)
    baseline = {p: base_params[p] for p in SPACE}
    require(all(value in SPACE[p] for p, value in baseline.items()), "Referans parametreler arama alanı dışında.")
    sign = lambda params: fingerprint([run_key, params])

    # A stopped process can leave a RUNNING trial. Requeue its fully proposed candidate;
    # verified fold files are indexed by parameters and are reused under the replacement trial number.
    for stalled in study.get_trials(deepcopy=False, states=(state.RUNNING,)):
        study.tell(stalled.number, state=state.FAIL)
        if set(stalled.params) == set(SPACE):
            study.enqueue_trial(stalled.params, user_attrs={
                "Resumed_From": stalled.number, "Reference": stalled.params == baseline,
            })
    known = study.get_trials(deepcopy=False, states=(state.COMPLETE, state.WAITING))
    if not any(t.params == baseline or t.user_attrs.get("Reference") for t in known):
        study.enqueue_trial(baseline, user_attrs={"Reference": True})
    data = None
    months = context[3]
    n_done = len(study.get_trials(deepcopy=False, states=(state.COMPLETE,)))
    require(n_done <= budget, "Study içinde yapılandırılan bütçeden fazla tamamlanmış deneme var.")
    while n_done < budget:
        # SQLite preserves trial history. Derive each sampler seed from the completed-trial index.
        study.sampler = tpe(seed=seed + n_done)
        trial = study.ask()
        settings = {name: trial.suggest_categorical(name, options) for name, options in SPACE.items()}
        key = sign(settings)
        reference = settings == baseline
        trial.set_user_attr("Reference", reference)
        trial.set_user_attr("Cache_Key", key)
        print(f"Trial {trial.number} · {n_done+1}/{budget} · {settings}", flush=True)
        candidates = {}
        if reference:
            candidates = archive
        else:
            folder = OUT / "fold_cache" / key
            folder.mkdir(parents=True, exist_ok=True)
            params = {**base_params, **settings}
            for fold in FOLDS:
                part = context[4][fold]
                fold_key = fingerprint([key, fold, row_digest(part["train"]), row_digest(part["val"])])
                if complete(folder / f"{fold}_complete.json", fold_key, fold_paths(folder, fold)):
                    candidates[fold] = fold_paths(folder, fold)
                    print(f"  {fold} · checkpoint kullanıldı", flush=True)
                else:
                    if data is None:
                        data = matrices_once(context, features, weights_reference)
                    candidates[fold] = cache_fold(folder, fold_key, fold, params, features, data[fold], months)
                    print(f"  {fold} · tamamlandı", flush=True)
        scores = {}
        for fold, paths in candidates.items():
            val = pd.read_csv(paths["metrics"]).query("Split == 'val'")
            require(len(val) == 1 and val.Fold.iat[0] == fold, "Trial fold metrik kapsamı farklı.")
            scores[fold] = float(val.Macro_F1.iat[0])
        trial.set_user_attr("Fold_Macro_F1", scores)
        trial.set_user_attr("Macro_F1_Std", float(np.std(list(scores.values()), ddof=1)))
        study.tell(trial, float(np.mean(list(scores.values()))))
        n_done += 1
        save(OUT / "trials.csv", trial_table(study))
    return study


def trial_table(study):
    rows = []
    for trial in study.get_trials(deepcopy=False):
        rows.append(dict(Trial=trial.number, State=trial.state.name, Objective_Macro_F1=trial.value,
                         Macro_F1_Std=trial.user_attrs.get("Macro_F1_Std"), Is_Reference=trial.user_attrs.get("Reference"),
                         Cache_Key=trial.user_attrs.get("Cache_Key"), Resumed_From=trial.user_attrs.get("Resumed_From"),
                         **{key: trial.params.get(key) for key in SPACE},
                         **{f"{fold}_Macro_F1": trial.user_attrs.get("Fold_Macro_F1", {}).get(fold) for fold in FOLDS}))
    return pd.DataFrame(rows)

def score_candidate(name, paths_by_fold, params, baseline, customers, context, key=None):
    fold_metrics, classes, frames = [], [], []
    for fold in FOLDS:
        paths = paths_by_fold[fold]
        if key:
            part = context[4][fold]
            fold_key = fingerprint([key, fold, row_digest(part["train"]), row_digest(part["val"])])
            require(complete(paths["model"].parent / f"{fold}_complete.json", fold_key, paths),
                    f"{name}/{fold} trial checkpoint dosyaları doğrulanamadı.")
        metrics = pd.read_csv(paths["metrics"])
        frame = pd.read_parquet(paths["predictions"])
        require(len(metrics) == 2 and metrics.Fold.eq(fold).all() and set(metrics.Split) == {"train", "val"}
                and frame.Fold.eq(fold).all(), f"{name}/{fold} kayıt kapsamı yanlış.")
        if not {"Trees", "Leaves"} <= set(metrics):
            booster = xgb.Booster(params={"nthread": 4})
            booster.load_model(paths["model"])
            metrics = metrics.assign(**model_size(booster))
        fold_metrics.append(metrics.assign(Candidate=name))
        classes.append(pd.read_csv(paths["classes"]).assign(Candidate=name))
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True).sort_values("Source_Row").reset_index(drop=True)
    if name == REFERENCE:
        fields = v13.KEYS + ["Predicted_Class", *PROB]
        pd.testing.assert_frame_equal(baseline[fields], predictions[fields], check_exact=True)
    paired, _ = v13.compare_predictions(baseline, predictions, customers, name)
    paired = paired.rename(columns={"V09_Predicted_Class": "V13_S04_Predicted_Class"})
    y = paired.True_Class.map(v11.TARGET)
    oof, oof_classes = v13.score_predictions(y, paired[PROB].to_numpy())
    sys = paired.loc[paired.Cohort.ne(v11.GROUPS[2])]
    require(sys.Anonymous_Customer.nunique() == 729 and len(sys) == 5832, "Sistematik kohort kapsamı farklı.")
    cohort, _ = v13.score_predictions(sys.True_Class.map(v11.TARGET), sys[PROB].to_numpy())
    metrics = pd.concat(fold_metrics, ignore_index=True)
    val = metrics.loc[metrics.Split.eq("val")].merge(
        metrics.loc[metrics.Split.eq("train"), ["Fold", "Log_Loss"]].rename(columns={"Log_Loss": "Train_Log_Loss"}),
        on="Fold", validate="one_to_one")
    require(len(val) == len(FOLDS), f"{name} için beş fold sonucu gerekli.")
    val["Log_Loss_Gap"] = val.Log_Loss - val.Train_Log_Loss
    summary = dict(Candidate=name, Macro_F1_Fold_Mean=val.Macro_F1.mean(), Macro_F1_Fold_Std=val.Macro_F1.std(ddof=1),
                   **{f"OOF_{metric}": value for metric, value in oof.items()},
                   Log_Loss_Gap_Mean=val.Log_Loss_Gap.mean(), Log_Loss_Gap_Std=val.Log_Loss_Gap.std(ddof=1),
                   Total_Train_Seconds=val.Train_Seconds.sum(), Mean_Trees=val.Trees.mean(), Mean_Leaves=val.Leaves.mean(),
                   **{f"Systematic_{metric}": value for metric, value in cohort.items()},
                   Systematic_Customers=729, Systematic_Rows=len(sys), Systematic_Fixed=int(sys.Fixed.sum()),
                   Systematic_Regressed=int(sys.Regressed.sum()), **{name: params[name] for name in SPACE})
    return summary, val, pd.concat(classes, ignore_index=True), oof_classes.assign(Candidate=name), paired


def evaluate(study, context, features, archive, fixed, hashes, run_key, seed, budget):
    _, legacy, customers, cohort_hashes = v11.read_reference()
    baseline_file = FIXED / "S04/oof.parquet"
    baseline = pd.read_parquet(baseline_file).sort_values("Source_Row").reset_index(drop=True)
    legacy = legacy.sort_values("Source_Row").reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline[v13.KEYS], legacy[v13.KEYS], check_dtype=False)
    baseline["Anonymous_Customer"] = legacy.Anonymous_Customer
    trial_frame = trial_table(study)
    save(OUT / "trials.csv", trial_frame)
    ranked = (trial_frame.loc[trial_frame.State.eq("COMPLETE")]
              .sort_values(["Objective_Macro_F1", "Trial"], ascending=[False, True])
              .drop_duplicates(subset="Cache_Key").head(3))
    require(len(ranked) == 3, "Tamamlanan çalışmada üç farklı parametre kombinasyonu gerekli.")
    complete_trials = {t.number: t for t in study.get_trials(deepcopy=False) if t.state.name == "COMPLETE"}
    selected_trials = [complete_trials[int(i)] for i in ranked.Trial]
    reports, fold_comparison, fold_classes, oof_classes = [], [], [], []
    base_params = fixed["Params"]
    base_summary, val, classes, oof_class, base_predictions = score_candidate(
        REFERENCE, archive, base_params, baseline, customers, context)
    base_folds, base_classes, base_oof_classes = val, classes, oof_class
    historic = FIXED / "oof_metrics.csv"
    registered = pd.read_csv(historic).set_index("Scenario").loc["S04"]
    for metric in SCORES:
        np.testing.assert_allclose(base_summary[f"OOF_{metric}"], registered[metric], atol=1e-10, rtol=0)
    reports.append(dict(Rank=np.nan, Trial=np.nan, **base_summary))
    fold_comparison.append(val)
    fold_classes.append(classes)
    oof_classes.append(oof_class)
    best = {}
    for rank, trial in enumerate(selected_trials, 1):
        key = trial.user_attrs["Cache_Key"]
        is_reference = trial.user_attrs["Reference"]
        params = {**base_params, **trial.params}
        name = f"T{trial.number:03}"
        if is_reference:
            summary = {**base_summary, "Candidate": name}
            predictions = base_predictions
            paths = archive
            fold_comparison.append(base_folds.assign(Candidate=name))
            fold_classes.append(base_classes.assign(Candidate=name))
            oof_classes.append(base_oof_classes.assign(Candidate=name))
        else:
            paths = {fold: fold_paths(OUT / "fold_cache" / key, fold) for fold in FOLDS}
            summary, val, classes, oof_class, predictions = score_candidate(name, paths, params, baseline, customers, context, key)
            fold_comparison.append(val)
            fold_classes.append(classes)
            oof_classes.append(oof_class)
        np.testing.assert_allclose(summary["Macro_F1_Fold_Mean"], trial.value, atol=1e-12, rtol=0)
        reports.append(dict(Rank=rank, Trial=trial.number, Same_As_Reference=is_reference, **summary))
        if rank == 1:
            best = dict(Trial=trial.number, Params=params, Models=paths, Predictions=predictions, Name=name,
                        Same_As_Reference=is_reference)
    selected_dir = OUT / "selected"
    models_dir = selected_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for fold, record in best["Models"].items():
        path = models_dir / f"{fold}.json"
        tmp = path.with_suffix(".tmp.json")
        copyfile(record["model"], tmp)
        tmp.replace(path)
    columns = v13.KEYS + ["Predicted_Class", *PROB, "Anonymous_Customer", "Cohort", "Label_Stability",
                          "V13_S04_Predicted_Class", "Fixed", "Regressed"]
    save(selected_dir / "oof.parquet", best["Predictions"][columns].assign(Trial=best["Trial"]))
    save(selected_dir / "hyperparameters.json", dict(Trial=best["Trial"], Params=best["Params"], Features=features,
         Same_As_Reference=best["Same_As_Reference"], Model_SHA256={f: sha(models_dir / f"{f}.json") for f in FOLDS}))
    summary = pd.DataFrame(reports)
    folds = pd.concat(fold_comparison, ignore_index=True)
    reference_fold = folds.loc[folds.Candidate.eq(REFERENCE)].set_index("Fold")
    for metric in [*SCORES, "Log_Loss_Gap"]:
        folds[f"Delta_{metric}_vs_Reference"] = folds[metric] - folds.Fold.map(reference_fold[metric])
    for metric in ["Macro_F1_Fold_Mean", "OOF_Macro_F1", "OOF_Accuracy", "OOF_Log_Loss", "Log_Loss_Gap_Mean"]:
        summary[f"Delta_{metric}_vs_Reference"] = summary[metric] - base_summary[metric]
    tables = {"top3_comparison": summary, "fold_comparison": folds,
              "fold_class_metrics": pd.concat(fold_classes, ignore_index=True),
              "oof_class_metrics": pd.concat(oof_classes, ignore_index=True)}
    for name, table in tables.items():
        save(OUT / f"{name}.csv", table)
    for p in (baseline_file, historic):
        hashes[source_key(p)] = source_sha(p)
    save(OUT / "metadata.json", dict(Run_Key=run_key, Study_Name=study.study_name, Reference=REFERENCE,
         Features=features, Objective="Mean fold Macro F1", Seed=seed, Trial_Budget=budget, Fold_Count=len(FOLDS),
         Search_Space=SPACE, Selected_Trial=best["Trial"], OOF_Rows=70000, Independent_Final_Performance=False,
         Sources_SHA256={**hashes, **cohort_hashes}))
    report = write_report(summary, best, budget, seed)
    figures(trial_frame, summary, folds)
    return tables, report, best["Trial"]


def write_report(summary, best, budget, seed):
    bullets = []
    for row in summary.itertuples():
        bullets.append(f"- **{row.Candidate}** · fold Macro F1 {row.Macro_F1_Fold_Mean:.6f} ± "
                       f"{row.Macro_F1_Fold_Std:.6f}, OOF Macro F1 {row.OOF_Macro_F1:.6f}, "
                       f"Accuracy {row.OOF_Accuracy:.6f}, Log Loss {row.OOF_Log_Loss:.6f}, "
                       f"validation–train log loss farkı {row.Log_Loss_Gap_Mean:.6f}. "
                       f"Sistematik kohort Accuracy {row.Systematic_Accuracy:.6f}; "
                       f"{row.Systematic_Fixed} düzelen ve {row.Systematic_Regressed} bozulan ay.")
    params_text = ", ".join(f"{name}={best['Params'][name]}" for name in SPACE)
    text = f"""# V16 · XGBoost hiperparametre optimizasyonu

{REFERENCE} 39 sabit sütunu, W09 ağırlıkları, FE01 ve F1–F5 müşteri ayrımları korundu. Optuna TPE ile {budget} deneme (tohum {seed}) beş dış fold’un Macro F1 ortalamasına göre sıralandı. Tüm ağaç sayıları eğitim öncesinde belirlendi. Referans kombinasyonunun beş kayıtlı fold sonucu aynı aramaya dahil edildi. Eşit ortalamalarda önceki trial numarası önceliklidir.

{chr(10).join(bullets)}

**Seçilen trial {best['Trial']}** · {params_text}. Eğitim süreleri ve ağaç/yaprak sayıları karşılaştırma tablosunda, seçilen beş model ve OOF dosyası selected klasöründe bulunur.

Aynı dış fold’lar hem hiperparametre seçimine hem değerlendirmeye hizmet ettiği için sonuçlar keşifsel CV bulgularıdır. 729 müşteri kohortu yalnız değerlendirmede kullanıldı.
"""
    save(OUT / "V16_Hyperparameter_Optimization_Raporu.md", text)
    return text


def figures(trials, summary, folds):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(ax, filename):
        ax.figure.tight_layout()
        ax.figure.savefig(folder / filename, dpi=180, bbox_inches="tight")
        plt.close(ax.figure)

    complete_rows = trials.loc[trials.State.eq("COMPLETE")].sort_values("Trial")
    _, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(complete_rows.Trial, complete_rows.Objective_Macro_F1, color="#256b89", s=18, label="Trial")
    ax.plot(complete_rows.Trial, complete_rows.Objective_Macro_F1.cummax(), color="#ad542b", label="O ana kadarki en iyi")
    ax.set(title="Optuna TPE arama geçmişi", xlabel="Trial numarası", ylabel="Beş fold ortalama Macro F1")
    ax.legend()
    finish(ax, "01_optuna_history.png")

    _, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(summary.Candidate, summary.Macro_F1_Fold_Mean, yerr=summary.Macro_F1_Fold_Std,
                fmt="o", color="#256b89", capsize=4)
    ax.set(title="Referans ve en iyi üç aday", ylabel="Fold Macro F1 ortalaması ± örnek standart sapması")
    finish(ax, "02_top3_macro_f1.png")

    _, ax = plt.subplots(figsize=(7, 4))
    for candidate, data in folds.groupby("Candidate", sort=False):
        ax.plot(data.Fold, data.Delta_Macro_F1_vs_Reference, marker="o", label=candidate)
    ax.axhline(0, color="#444444", linewidth=.8)
    ax.set(title="V13-S04’e göre eşleştirilmiş fold farkı", ylabel="Macro F1 farkı")
    ax.legend()
    finish(ax, "03_paired_fold_macro_f1.png")


def run(seed=42, budget=40):
    try:
        import optuna
    except ModuleNotFoundError as error:
        if error.name != "optuna":
            raise
        raise ModuleNotFoundError("Optuna eksik. Notebook ortamında python -m pip install optuna komutuyla kurun.") from error
    require(budget >= 3 and seed >= 0, "Arama bütçesi ve tohum geçersiz.")
    context = v13.load_context()
    fixed, features, archive, weights_reference, hashes = load_reference(context)
    OUT.mkdir(parents=True, exist_ok=True)
    run_key = fingerprint(dict(Protocol="V16-tpe-fixed-S04-v1", Sources=hashes, Features=features,
                               Reference_Params=fixed["Params"], Space=SPACE, Seed=seed, Budget=budget,
                               XGBoost=xgb.__version__, Optuna=optuna.__version__, Sklearn=sklearn_version,
                               NumPy=np.__version__, Pandas=pd.__version__))
    study = search(context, features, archive, weights_reference, fixed["Params"], run_key, seed, budget, optuna)
    return evaluate(study, context, features, archive, fixed, hashes, run_key, seed, budget)
