"""Kayıtlı ordinal modeller için yalnızca doğrulama kümesinde karar eşiği seçimi."""

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep

BASE = ROOT / "outputs/models/ordinal_logistic_regression"
RUNS = {"split_A": "run_20261216_231557", "split_B": "run_20261216_231623"}
LABELS = list(prep.CLASS_LABELS)


def optimize_thresholds(scores, y):
    # Eşit skorları bölmeden her kesim çifti için F1 = 2 TP / (gerçek + tahmin).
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
        # İki eşik aynı skor aralığına düşerse orta sınıf tahmini boş kalabilir.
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


def run_experiment(df, split, run):
    source = BASE / split / run
    saved = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    artifact = joblib.load(source / "model.joblib")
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
        "decision_thresholds": thresholds, "decision_rule": "low if score < t1, middle if score < t2, else high",
        "argmax_validation_metrics": reference, "validation_metrics": optimized,
        "test_evaluated": False,
    }
    folder = BASE / "threshold_optimization" / split / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{split} | Macro-F1 {reference['macro_f1']:.4f} → {optimized['macro_f1']:.4f} | {folder}")


if __name__ == "__main__":
    dataset = prep.load_modeling_dataset(
        root=ROOT, usecols=prep.NUMERIC_FEATURES + prep.CATEGORICAL_FEATURES
    )
    for split_name, run_name in RUNS.items():
        run_experiment(dataset, split_name, run_name)
