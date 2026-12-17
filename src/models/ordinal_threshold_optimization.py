import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep

BASE = ROOT / "outputs/models/ordinal_logistic_regression"
SPLINE_PARAMS = {"n_knots": 5, "degree": 3, "include_bias": False}
LABELS = list(prep.CLASS_LABELS)


def optimize_thresholds(scores, y):
    order = np.argsort(scores)
    values, cuts = np.unique(scores[order], return_index=True)
    cuts = np.r_[cuts, len(scores)]
    bounds = np.r_[values, np.nextafter(values[-1], np.inf)]
    counts = (y[order, None] == np.asarray(LABELS)).cumsum(axis=0)
    prefix = np.vstack((np.zeros(3, dtype=int), counts))[cuts]
    support = prefix[-1]
    if not np.isfinite(scores).all() or np.any(support == 0):
        raise ValueError("Sonlu skorlar ve üç doğrulama sınıfı gerekli.")
    low = 2 * prefix[:, 0] / (support[0] + cuts)
    high = 2 * (support[2] - prefix[:, 2]) / (support[2] + len(y) - cuts)
    best = -1.0
    for i, start in enumerate(cuts):
        middle = 2 * (prefix[i:, 1] - prefix[i, 1]) / (support[1] + cuts[i:] - start)
        macro = (low[i] + middle + high[i:]) / 3
        left = np.nextafter(bounds[i], -np.inf)
        if i and left <= values[i - 1]:
            macro[0] = -np.inf
        j = i + int(macro.argmax())
        if macro[j - i] > best:
            best = macro[j - i]
            thresholds = [float(left if i == j else bounds[i]), float(bounds[j])]
    return thresholds


def metrics(y, prediction):
    report = classification_report(y, prediction, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "report": report,
        "quadratic_weighted_kappa": float(cohen_kappa_score(
            y, prediction, labels=LABELS, weights="quadratic"
        )),
        "confusion_matrix": confusion_matrix(y, prediction, labels=LABELS).tolist(),
    }


def load_spline_run(split):
    for path in sorted((BASE / split).glob("run_*/metrics.json"), reverse=True):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("split") != split or saved.get("model") != "OrdinalLogisticRegression"
                or saved.get("use_spline_features") is not True
                or saved.get("spline_params") != SPLINE_PARAMS
                or saved.get("use_polynomial_features") is not False
                or saved.get("use_feature_engineering") is not False
                or saved["best_params"].get("class_weight") not in ("balanced", "custom")
                or not path.with_name("model.joblib").is_file()):
            continue
        artifact = joblib.load(path.with_name("model.joblib"))
        transformer = artifact["preprocessor"]
        steps = transformer.named_transformers_["num"].steps
        spline = next((step for _, step in steps if isinstance(step, SplineTransformer)), None)
        if (spline is None or any(getattr(spline, k) != v for k, v in SPLINE_PARAMS.items())
                or list(transformer.get_feature_names_out()) != artifact["feature_names"]):
            raise ValueError(f"Spline pipeline kayıtla uyuşmuyor: {path}")
        return path.parent.name, saved, artifact
    raise FileNotFoundError(f"{split} için ağırlıklı spline modeli bulunamadı.")


def run_experiment(df, split):
    run, saved, artifact = load_spline_run(split)
    model, transformer = artifact["model"], artifact["preprocessor"]
    params = saved["best_params"]
    if (saved["split"] != split or list(model.classes_) != LABELS
            or params["class_weight"] not in ("balanced", "custom")
            or model.class_weight != params["class_weight"] or model.l2 != params["l2"]):
        raise ValueError(f"{split} için kayıtlı model ve parametreler uyuşmuyor.")

    validation = df.loc[df[split].eq("Doğrulama")]
    y = validation[prep.TARGET_COL].to_numpy()
    clean, *_ = prep.clean_features(validation)
    X = transformer.transform(clean.loc[:, transformer.feature_names_in_])
    reference = metrics(y, model.predict(X))
    if reference["confusion_matrix"] != saved["validation_metrics"]["confusion_matrix"]:
        raise ValueError(f"{split} doğrulama tahminleri kayıtla eşleşmiyor.")

    scores = X @ model.coef_
    thresholds = optimize_thresholds(scores, y)
    prediction = model.classes_[np.searchsorted(thresholds, scores, side="right")]
    optimized = metrics(y, prediction)
    summary = {
        "split": split, "classes": LABELS, "source_run": run, "best_params": params,
        "use_spline_features": True, "spline_params": SPLINE_PARAMS,
        "decision_thresholds": thresholds, "decision_rule": "low if score < t1, middle if score < t2, else high",
        "argmax_validation_metrics": reference, "validation_metrics": optimized,
        "test_evaluated": False,
    }
    folder = BASE / "threshold_optimization" / "spline" / split / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{split} | Macro-F1 {reference['macro_f1']:.4f} → {optimized['macro_f1']:.4f} | {folder}")


if __name__ == "__main__":
    dataset = prep.load_modeling_dataset(
        root=ROOT, usecols=prep.NUMERIC_FEATURES + prep.CATEGORICAL_FEATURES
    )
    for split_name in ("split_A", "split_B"):
        run_experiment(dataset, split_name)
