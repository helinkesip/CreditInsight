"""V19 custom multiclass losses with frozen T017 training folds and argmax decisions."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import log_softmax
from sklearn import __version__ as sklearn_version

from . import decision_optimization as v17
from . import hyperparameter_optimization as v16
from . import nested_feature_selection as v13
from . import systematic_error_shap as v11
from .nested_feature_selection import commit, complete, fingerprint, row_digest
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, require, save, sha
from ._layout import source_key, source_sha

OUT = v11.HIST / "V19"
LABEL_COUNT = len(LABELS)
PENALTY = 0.5
HESSIAN_FLOOR = 1e-6
SCORES = ("Macro_F1", "Accuracy", "Log_Loss")
ORDINAL = np.abs(np.arange(LABEL_COUNT)[:, None] - np.arange(LABEL_COUNT)[None, :]).astype(float)
EXPERIMENTAL = np.array([[0, 2, 4], [1, 0, 2], [2, 1, 0]], dtype=float)
SCENARIOS = {
    "S00": "Cross-Entropy · V16-T017",
    "S01": "Focal γ=1",
    "S02": "Focal γ=2",
    "S03": "Cross-Entropy + beklenen ordinal mesafe",
    "S04": "Cross-Entropy + beklenen deneysel maliyet",
}
SCENARIO_CONFIG = {
    "S00": (0, None),
    "S01": (1, None),
    "S02": (2, None),
    "S03": (0, ORDINAL / ORDINAL.max()),
    "S04": (0, EXPERIMENTAL / EXPERIMENTAL.max()),
}


def derivatives(margins, labels, gamma=0, costs=None):
    """Return exact per-row loss and gradient, plus a positive diagonal Hessian upper bound."""
    z = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    require(z.shape == (len(y), LABEL_COUNT) and np.isfinite(z).all()
            and np.isin(y, v13.CODES).all() and gamma in (0, 1, 2), "Özel objective girdileri geçersiz.")
    row = np.arange(len(y))
    lp = log_softmax(z, axis=1)
    p = np.exp(lp)
    log_q = lp[row, y]
    q = p[row, y]
    fail = -np.expm1(log_q)
    residual = p.copy()
    residual[row, y] = -fail
    loss = -log_q
    grad = residual
    hess = 2.0 * p * (1.0 - p)
    if gamma:
        # Focal gradient = scale * (p - one_hot). Curvature also contains a rank-one term.
        scale = fail**gamma - gamma * q * fail**(gamma - 1) * log_q
        beta = gamma * q * fail**(gamma - 1) * (2.0 + log_q)
        if gamma == 2:
            beta -= 2.0 * q**2 * log_q
        loss = loss * fail**gamma
        grad = scale[:, None] * residual
        hess = scale[:, None] * hess + np.maximum(beta, 0)[:, None] * np.abs(residual) * np.abs(residual).sum(axis=1, keepdims=True)
    elif costs is not None:
        cost = costs[y]
        expected = np.sum(p * cost, axis=1)
        centered = cost - expected[:, None]
        loss = loss + PENALTY * expected
        grad = residual + PENALTY * p * centered
        # H is a graph Laplacian with pair weights p_i p_j [1 + lambda (d_i + d_j)].
        pair = p[:, :, None] * p[:, None, :] * (
            1.0 + PENALTY * (centered[:, :, None] + centered[:, None, :]))
        axis = np.arange(LABEL_COUNT)
        pair[:, axis, axis] = 0
        hess = 2.0 * np.abs(pair).sum(axis=2)
    hess = np.maximum(hess, HESSIAN_FLOOR)
    require(np.isfinite(loss).all() and np.isfinite(grad).all() and np.isfinite(hess).all() and (hess > 0).all(),
            "Özel objective sonlu gradyan veya pozitif Hessian üretmedi.")
    return loss, grad, hess


def objective(scenario, base_score=None):
    gamma, costs = SCENARIO_CONFIG[scenario]
    first = True

    def callback(raw, train):
        nonlocal first
        labels = train.get_label()
        weights = train.get_weight().astype(float)
        require(np.isin(labels, v13.CODES).all() and weights.shape == labels.shape
                and np.isfinite(weights).all() and (weights > 0).all(), "DMatrix hedefi veya W09 ağırlığı geçersiz.")
        margins = np.asarray(raw).reshape(len(labels), LABEL_COUNT)
        if first and base_score is not None:
            np.testing.assert_allclose(margins, np.broadcast_to(base_score, margins.shape), atol=1e-7, rtol=0)
        first = False
        _, grad, hess = derivatives(margins, labels, gamma, costs)
        # Custom xgb.train objectives receive weights as metadata. Apply W09 to derivatives here once.
        g = np.asarray(grad * weights[:, None], dtype=np.float32, order="C")
        h = np.asarray(hess * weights[:, None], dtype=np.float32, order="C")
        require(np.isfinite(g).all() and np.isfinite(h).all() and (h > 0).all(), "Ağırlıklı türevler geçersiz.")
        return g, h

    return callback


def validate_objectives():
    rng = np.random.default_rng(42)
    z = np.vstack([rng.normal(0, 2, (12, LABEL_COUNT)), [14.0, -3.0, -8.0], [-8.0, 14.0, -3.0]])
    y = np.arange(len(z)) % LABEL_COUNT
    eps = 1e-5

    def diff(loss, field):
        delta = np.zeros_like(z)
        delta[:, field] = eps
        return (loss(z + delta) - loss(z - delta)) / (2 * eps)

    p = np.exp(log_softmax(z, axis=1))
    ce, grad, hess = derivatives(z, y, gamma=0)
    np.testing.assert_allclose(ce, -log_softmax(z, axis=1)[np.arange(len(y)), y], atol=1e-14, rtol=0)
    np.testing.assert_allclose(grad, p - np.eye(LABEL_COUNT)[y], atol=1e-14, rtol=0)
    np.testing.assert_allclose(hess, np.maximum(2 * p * (1 - p), HESSIAN_FLOOR), atol=1e-14, rtol=0)

    class SyntheticDMatrix:
        def get_label(self):
            return y

        def get_weight(self):
            return np.linspace(.6, 1.4, len(y))

    check = SyntheticDMatrix()
    results = []
    for scenario, (gamma, costs) in SCENARIO_CONFIG.items():
        evaluate = lambda raw: derivatives(raw, y, gamma, costs)
        _, exact, majorant = evaluate(z)
        finite = np.column_stack([diff(lambda raw: evaluate(raw)[0], k) for k in range(LABEL_COUNT)])
        np.testing.assert_allclose(exact, finite, atol=1e-7, rtol=3e-5)
        curvature = np.stack([diff(lambda raw: evaluate(raw)[1], k) for k in range(LABEL_COUNT)], axis=-1)
        upper = majorant[:, :, None] * np.eye(LABEL_COUNT)[None, :, :]
        smallest = float(np.linalg.eigvalsh(upper - (curvature + curvature.transpose(0, 2, 1)) / 2).min())
        require(smallest >= -1e-7, f"{scenario} sayısal Hessian üst sınırı doğrulanamadı.")
        weighted_g, weighted_h = objective(scenario)(z, check)
        np.testing.assert_allclose(weighted_g, exact * check.get_weight()[:, None], atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(weighted_h, majorant * check.get_weight()[:, None], atol=1e-7, rtol=1e-6)
        derivatives([[1000, -1000, 0], [-1000, 1000, 0], [0, 0, 0]], [1, 1, 2], gamma, costs)
        results.append(dict(Scenario=scenario, Max_Gradient_Error=float(np.abs(exact - finite).max()),
                            Min_Diagonal_Upper_Bound_Eigenvalue=smallest, W09_Once=True))
    return pd.DataFrame(results)


def archived_base_score(model_path):
    params = v11.read_json(model_path)["learner"]["learner_model_param"]
    score = json.loads(params["base_score"])
    require(np.asarray(score).shape == (LABEL_COUNT,) and np.isfinite(score).all(),
            "T017 sınıf başlangıç marjları geçersiz.")
    return score


def train_fold(scenario, fold, data, features, params, base_score, months, key):
    folder = OUT / "runs" / scenario
    folder.mkdir(parents=True, exist_ok=True)
    paths = v16.fold_paths(folder, fold)
    marker = folder / f"{fold}_complete.json"
    if complete(marker, key, paths):
        print(f"{scenario}/{fold} · doğrulanmış checkpoint kullanıldı", flush=True)
        return paths
    xt, yt, xv, yv, val, w09 = data
    core = {name: value for name, value in params.items()
            if name not in {"n_estimators", "n_jobs", "random_state", "eval_metric"}}
    core.update(nthread=params["n_jobs"], seed=params["random_state"], disable_default_eval_metric=1,
                base_score=base_score, boost_from_average=0)
    dt = xgb.DMatrix(xt, label=yt, weight=w09, nthread=params["n_jobs"])
    dv = xgb.DMatrix(xv, label=yv, nthread=params["n_jobs"])
    print(f"{scenario}/{fold} · {params['n_estimators']} tur", flush=True)
    start = perf_counter()
    booster = xgb.train(core, dt, num_boost_round=params["n_estimators"],
                        obj=objective(scenario, base_score), verbose_eval=False)
    elapsed = perf_counter() - start
    require(booster.feature_names == features and booster.num_boosted_rounds() == params["n_estimators"],
            "V19 ağaç turu veya sütun sırası farklı.")
    v13.write_model(paths["model"], booster)
    np.testing.assert_allclose(archived_base_score(paths["model"]), base_score, rtol=0, atol=1e-7)
    complexity = v16.model_size(booster)
    rows, classes = [], []
    for split, matrix, y in (("train", dt, yt), ("val", dv, yv)):
        raw = booster.predict(matrix, output_margin=True, strict_shape=True)
        require(raw.shape == (len(y), LABEL_COUNT) and np.isfinite(raw).all(), "Ham marjlar geçersiz.")
        probs = np.exp(log_softmax(raw.astype(float), axis=1))
        scores, by_class = v13.score_predictions(y, probs)
        rows.append(dict(Fold=fold, Split=split, Features=len(features), Train_Seconds=elapsed, **scores, **complexity))
        classes.append(by_class.assign(Fold=fold, Split=split))
        if split == "val":
            frame = v13.frame_predictions(val, fold, probs, months)
            save(paths["predictions"], frame)
    save(paths["metrics"], pd.DataFrame(rows))
    save(paths["classes"], pd.concat(classes, ignore_index=True))
    commit(marker, key, paths, Features=features, Base_Score=base_score, Scenario=scenario)
    return paths

def evaluate(paths_by_scenario, context, archives, hashes, params, features, derivatives_audit, base_scores):
    _, legacy, customers, cohort_hashes = v11.read_reference()
    baseline, baseline_hashes = v17.validate_outer(context, archives, legacy)
    fold_stats, fold_classes, oof_stats, oof_classes, confusion, distance, populations, transitions = (
        [] for _ in range(8))
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for scenario, paths_by_fold in paths_by_scenario.items():
        for fold, paths in paths_by_fold.items():
            metrics = pd.read_csv(paths["metrics"])
            require(len(metrics) == 2 and metrics.Fold.eq(fold).all() and set(metrics.Split) == {"train", "val"},
                    f"{scenario}/{fold} kayıtlı metrik kapsamı farklı.")
            fold_stats.append(metrics.assign(Scenario=scenario))
            classes = pd.read_csv(paths["classes"])
            fold_classes.append(classes.assign(Scenario=scenario))
        gathered = pd.concat([pd.read_parquet(paths["predictions"]) for paths in paths_by_fold.values()], ignore_index=True)
        gathered = gathered.sort_values("Source_Row").reset_index(drop=True)
        np.testing.assert_array_equal(v17.checked_probabilities(gathered).argmax(axis=1), gathered.Predicted_Class.map(TARGET))
        paired, timeline = v13.compare_predictions(baseline, gathered, customers, scenario)
        scores, classes = v13.score_predictions(paired.True_Class.map(TARGET), paired[PROB].to_numpy())
        if scenario == "S00":
            registered = pd.read_csv(v17.V16 / "top3_comparison.csv").query("Trial == 17").iloc[0]
            for metric in SCORES:
                np.testing.assert_allclose(scores[metric], registered[f"OOF_{metric}"], atol=1e-10, rtol=0)
        oof_stats.append(dict(Scenario=scenario, **scores, Fixed=int(paired.Fixed.sum()), Regressed=int(paired.Regressed.sum())))
        oof_classes.append(classes.assign(Scenario=scenario))
        for fold, block in [("OOF", paired), *paired.groupby("Fold")]:
            _, _, matrix = v17.classification(block)
            confusion.append(matrix.assign(Scenario=scenario, Fold=fold))
            gap = (block.True_Class.map(TARGET) - block.Predicted_Class.map(TARGET)).abs()
            n = len(block)
            near, far = int(gap.eq(1).sum()), int(gap.eq(2).sum())
            distance.append(dict(Scenario=scenario, Fold=fold, Rows=n, Adjacent_Errors=near, Far_Errors=far,
                                 Adjacent_Error_Rate=near / n, Far_Error_Rate=far / n,
                                 Far_Share_Among_Errors=far / (near + far) if near + far else np.nan))
        cohort, temporal = v13.special_scores(paired, timeline, scenario)
        populations.extend(cohort)
        transitions.extend(temporal)
        columns = v13.KEYS + ["Scenario", "Predicted_Class", "V09_Predicted_Class", *PROB,
                              "Anonymous_Customer", "Cohort", "Label_Stability", "Fixed", "Regressed"]
        save(pred_dir / f"{scenario}_oof.parquet",
             paired[columns].rename(columns={"V09_Predicted_Class": "V16_T017_Argmax_Class"}))
    metrics = pd.concat(fold_stats, ignore_index=True)
    idx = ["Scenario", "Fold"]
    val = metrics.loc[metrics.Split.eq("val")].merge(
        metrics.loc[metrics.Split.eq("train"), [*idx, "Log_Loss"]].rename(columns={"Log_Loss": "Train_Log_Loss"}),
        on=idx, validate="one_to_one")
    val["Log_Loss_Gap"] = val.Log_Loss - val.Train_Log_Loss
    baseline_folds = val.loc[val.Scenario.eq("S00")].set_index("Fold")
    for metric in [*SCORES, "Log_Loss_Gap"]:
        val[f"Delta_{metric}_vs_S00"] = val[metric] - val.Fold.map(baseline_folds[metric])
    columns = [*SCORES, "Log_Loss_Gap", "Train_Seconds", "Trees", "Leaves", "Delta_Macro_F1_vs_S00"]
    summary = val.groupby("Scenario")[columns].agg(["mean", "std"])
    summary.columns = ["_".join(names) for names in summary.columns]
    conf = pd.concat(confusion, ignore_index=True)
    directions = conf.loc[conf.True_Class.ne(conf.Predicted_Class)].copy()
    directions["Distance"] = (directions.True_Class.map(TARGET) - directions.Predicted_Class.map(TARGET)).abs()
    control = directions.loc[directions.Scenario.eq("S00")].set_index(["Fold", "True_Class", "Predicted_Class"])
    directions["Delta_Count_vs_S00"] = directions.Count - control.Count.reindex(pd.MultiIndex.from_frame(
        directions[["Fold", "True_Class", "Predicted_Class"]])).to_numpy()
    oof = pd.DataFrame(oof_stats)
    for metric in SCORES:
        oof[f"Delta_{metric}_vs_S00"] = oof[metric] - oof.loc[oof.Scenario.eq("S00"), metric].iat[0]
    cohorts = pd.DataFrame(populations)
    temporal = pd.DataFrame(transitions)
    error_distance = pd.DataFrame(distance)
    outputs = {"objective_checks": derivatives_audit, "fold_metrics": metrics, "fold_comparison": val,
               "fold_summary": summary.reset_index(), "oof_metrics": oof,
               "fold_class_metrics": pd.concat(fold_classes, ignore_index=True),
               "oof_class_metrics": pd.concat(oof_classes, ignore_index=True),
               "confusion_matrices": conf, "error_directions": directions,
               "adjacent_and_far_errors": error_distance, "customer_cohorts": cohorts,
               "temporal_transition_metrics": temporal}
    for name, frame in outputs.items():
        save(OUT / f"{name}.csv", frame)
    save(OUT / "metadata.json", dict(Reference="V16-T017", Reference_Fold_Models={
        f: {"Path": (v17.V16 / "selected/models" / f"{f}.json").relative_to(ROOT).as_posix(),
            "SHA256": sha(v17.V16 / "selected/models" / f"{f}.json")} for f in FOLDS},
        Params=params, Features=features, Class_Order=LABELS, Decision="argmax", Weighting="W09 once",
        Base_Score_By_Fold=base_scores, Scenarios=SCENARIOS, Penalty=PENALTY, Hessian_Floor=HESSIAN_FLOOR,
        Ordinal_Raw=ORDINAL.tolist(), Ordinal_Normalized=SCENARIO_CONFIG["S03"][1].tolist(),
        Experimental_Cost_Raw=EXPERIMENTAL.tolist(), Experimental_Cost_Normalized=SCENARIO_CONFIG["S04"][1].tolist(),
        OOF_Rows=70000, Sources_SHA256={**hashes, **cohort_hashes, **baseline_hashes}))
    report = write_report(oof, summary, error_distance, cohorts, temporal)
    figures(oof, directions, error_distance)
    return outputs, report


def run():
    from .hard_example_reweighting import V13, reference_setup

    audit = validate_objectives()
    context = v13.load_context()
    selected, archives, hashes = v17.reference(context)
    features, params = selected["Features"], selected["Params"]
    weights = reference_setup(v11.read_json(V13 / "metadata.json"), context[0], context[4])
    base_scores = {f: archived_base_score(v17.V16 / "selected/models" / f"{f}.json") for f in FOLDS}
    for p in (Path(__file__), Path(v17.__file__), Path(v16.__file__), V13 / "metadata.json",
              *[weights[f]["Paths"]["weights"] for f in FOLDS]):
        hashes[source_key(p)] = source_sha(p)
    run_key = fingerprint(dict(Protocol="V19-custom-loss-v1", Features=features, Params=params, Sources=hashes,
                               Base_Scores=base_scores, XGBoost=xgb.__version__, Sklearn=sklearn_version,
                               NumPy=np.__version__, Pandas=pd.__version__))
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "objective_checks.csv", audit)
    reference_folder = archives[FOLDS[0]].parent
    paths_by_scenario = {"S00": {f: v16.fold_paths(reference_folder, f) for f in FOLDS}}
    matrices = None
    for scenario in tuple(SCENARIOS)[1:]:
        paths_by_scenario[scenario] = {}
        for fold in FOLDS:
            partition = context[4][fold]
            key = fingerprint([run_key, scenario, fold, row_digest(partition["train"]), row_digest(partition["val"])])
            folder = OUT / "runs" / scenario
            files = v16.fold_paths(folder, fold)
            if complete(folder / f"{fold}_complete.json", key, files):
                print(f"{scenario}/{fold} · doğrulanmış checkpoint kullanıldı", flush=True)
            else:
                if matrices is None:
                    matrices = v16.matrices_once(context, features, weights)
                files = train_fold(scenario, fold, matrices[fold], features, params, base_scores[fold], context[3], key)
            paths_by_scenario[scenario][fold] = files
    return evaluate(paths_by_scenario, context, archives, hashes, params, features, audit, base_scores)


def write_report(oof, summary, distance, cohorts, temporal):
    far = distance.loc[distance.Fold.eq("OOF")].set_index("Scenario")
    systemic = cohorts.loc[cohorts.Cohort.eq("Sistematik · tümü")].set_index("Scenario")
    transition = temporal.loc[temporal.Direction.eq("Gerçek geçiş")].set_index("Scenario")
    lines = []
    for row in oof.itertuples():
        s = row.Scenario
        stats = summary.loc[s]
        lines.append(f"- **{s} · {SCENARIOS[s]}**. Fold Macro F1 {stats.Macro_F1_mean:.6f} ± {stats.Macro_F1_std:.6f}, "
                     f"OOF Macro F1 {row.Macro_F1:.6f}, Accuracy {row.Accuracy:.6f}, Log Loss {row.Log_Loss:.6f}. "
                     f"Uzak hata %{100 * far.at[s, 'Far_Error_Rate']:.2f}, sistematik kohortta "
                     f"{systemic.at[s, 'Fixed']} düzelen ve {systemic.at[s, 'Regressed']} bozulan ay. "
                     f"Gerçek geçiş ayı doğruluğu %{100 * transition.at[s, 'Accuracy']:.2f}.")
    text = f"""# V19 · Alternatif XGBoost kayıp fonksiyonları

S00 kayıtlı V16-T017’dir. Bütün senaryolarda 39 özellik, T017 ayarları, F1–F5, fold’a ait T017 başlangıç marjları, W09 ve argmax korunur. Log Loss karşılaştırmaları ağırlıksız cross-entropy ile ortak ölçekte raporlanır. S01/S02 focal ağırlığı yalnızca gerçek sınıf olasılığına bağlıdır. S03/S04 beklenen sınıf mesafesi veya deneysel maliyet cezasını cross-entropy’ye 0,5 katsayısıyla ekler. S04 matrisi varsayımsal deney maliyetidir.

{chr(10).join(lines)}

Uzak hata Poor ↔ Good hatasıdır. Komşu ve uzak hata oranlarının paydası tüm OOF kayıtlarıdır. Tam geçiş önceki ve mevcut sınıfın birlikte doğru tahmin edilmesini gerektirir. Objective kontrol tablosu sayısal gradyan, pozitif Hessian yaklaşımı ve W09 uygulamasını özetler. Aynı CV verisi daha önce model ve özellik seçiminde kullanıldığı için sonuçlar keşifsel CV karşılaştırmasıdır.
"""
    save(OUT / "V19_Alternative_Loss_Functions_Raporu.md", text)
    return text


def figures(oof, directions, distance):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(ax, filename):
        ax.figure.tight_layout()
        ax.figure.savefig(folder / filename, dpi=180, bbox_inches="tight")
        plt.close(ax.figure)

    ax = oof.set_index("Scenario")[["Macro_F1", "Accuracy"]].plot.bar(rot=0, color=["#256b89", "#65a183"])
    ax.set(title="Birleşik OOF Macro F1 ve doğruluk", ylabel="Skor", xlabel="")
    finish(ax, "01_oof_performance.png")
    ax = distance.loc[distance.Fold.eq("OOF")].set_index("Scenario")[
        ["Adjacent_Error_Rate", "Far_Error_Rate"]].rename(
        columns={"Adjacent_Error_Rate": "Komşu", "Far_Error_Rate": "Uzak"}).plot.bar(rot=0, color=["#256b89", "#ad542b"])
    ax.set(title="Komşu ve uzak sınıf hata oranı", ylabel="Tüm OOF kayıtları içindeki pay", xlabel="")
    finish(ax, "02_error_distance.png")
    table = directions.loc[directions.Fold.eq("OOF")].copy()
    table["Direction"] = table.True_Class + " → " + table.Predicted_Class
    grid = table.pivot(index="Scenario", columns="Direction", values="Delta_Count_vs_S00").drop(index="S00")
    bound = max(1, np.abs(grid.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=20, ha="right")
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_title("Altı hata yönünde T017’ye göre kayıt sayısı değişimi")
    fig.colorbar(im, ax=ax, label="Yeni − referans")
    finish(ax, "03_error_directions.png")
