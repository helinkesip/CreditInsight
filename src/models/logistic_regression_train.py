from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import datetime
from time import sleep

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocessing as prep

SPLIT_COLS = ("split_A", "split_B")
MODEL_FAMILY = "linear_mlp"
RANDOM_STATE = 42
CLASS_LABELS = list(prep.CLASS_LABELS)


def load_data(split_col: str) -> dict:
    df = prep.load_modeling_dataset(root=PROJECT_ROOT)
    data = prep.prepare_experiment_data(
        df=df,
        split_col=split_col,
        model_family=MODEL_FAMILY,
    )
    return data

C_GRID = (0.01, 0.1, 1.0, 10.0)


def evaluate_model(model: LogisticRegression, X: np.ndarray, y: pd.Series) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y, y_pred, average="weighted")),
        "roc_auc_ovr": float(
            roc_auc_score(y, y_proba, multi_class="ovr", average="macro", labels=model.classes_)
        ),
        "log_loss": float(log_loss(y, y_proba, labels=model.classes_)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=CLASS_LABELS).tolist(),
        "report": classification_report(y, y_pred, labels=CLASS_LABELS, output_dict=True),
    }


def tune_model(data: dict) -> tuple[LogisticRegression, dict, list[dict]]:
    weight_options = {"none": None, "balanced": data["class_weights"]}
    history: list[dict] = []
    best_model: LogisticRegression | None = None
    best_cfg: dict = {}
    best_score = -1.0

    for w_name, cw in weight_options.items():
        for c in C_GRID:
            model = LogisticRegression(
                C=c,
                class_weight=cw,
                solver="lbfgs",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
            model.fit(data["X_train"], data["y_train"])
            val_metrics = evaluate_model(model, data["X_val"], data["y_val"])

            history.append({
                "class_weight": w_name,
                "C": c,
                "val_macro_f1": round(val_metrics["macro_f1"], 4),
                "val_roc_auc_ovr": round(val_metrics["roc_auc_ovr"], 4),
                "val_log_loss": round(val_metrics["log_loss"], 4),
            })

            if val_metrics["macro_f1"] > best_score:
                best_score = val_metrics["macro_f1"]
                best_model = model
                best_cfg = {"class_weight": w_name, "C": c, "val_metrics": val_metrics}

    assert best_model is not None
    return best_model, best_cfg, history


def extract_top_coefficients(
    model: LogisticRegression,
    feature_names: list[str],
    top_k: int = 8,
) -> dict[str, dict[str, list[dict]]]:
    top_coefs: dict[str, dict[str, list[dict]]] = {}
    for cls, coefs in zip(model.classes_, model.coef_):
        s = pd.Series(coefs, index=feature_names)
        top_coefs[str(cls)] = {
            "positive": [
                {"feature": k, "coef": round(float(v), 4)}
                for k, v in s[s > 0].nlargest(top_k).items()
            ],
            "negative": [
                {"feature": k, "coef": round(float(v), 4)}
                for k, v in s[s < 0].nsmallest(top_k).items()
            ],
        }
    return top_coefs


def save_artifacts(
    model: LogisticRegression,
    data: dict,
    summary: dict,
) -> tuple[Path, Path]:
    split_dir = (
        PROJECT_ROOT / "outputs" / "models"
        / "logistic_regression" / data["split_col"]
    )
    split_dir.mkdir(parents=True, exist_ok=True)

    while True:
        run_dir = split_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            sleep(0.1)

    model_path = run_dir / "model.joblib"
    metrics_path = run_dir / "metrics.json"

    joblib.dump(
        {
            "model": model,
            "preprocessor": data["preprocessor"],
            "feature_names": data["feature_names"],
            "classes": list(model.classes_),
        },
        model_path,
    )
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return model_path, metrics_path


def run_experiment(split_col: str) -> None:
    data = load_data(split_col)
    best_model, best_cfg, history = tune_model(data)

    test_metrics = evaluate_model(best_model, data["X_test"], data["y_test"])

    summary = {
        "model": "LogisticRegression",
        "split": split_col,
        "model_family": MODEL_FAMILY,
        "best_params": {"class_weight": best_cfg["class_weight"], "C": best_cfg["C"]},
        "tuning_history": history,
        "validation_metrics": best_cfg["val_metrics"],
        "test_metrics": test_metrics,
        "top_coefficients": extract_top_coefficients(best_model, data["feature_names"]),
    }

    model_path, metrics_path = save_artifacts(best_model, data, summary)

    print(f"\n--- {split_col} | Doğrulama Taraması ---")
    print(pd.DataFrame(history).to_string(index=False))
    print(f"\nEn iyi ayar : C={best_cfg['C']}, class_weight={best_cfg['class_weight']}")
    print(
        f"Test        : Accuracy={test_metrics['accuracy']:.4f} | "
        f"Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"ROC-AUC(OvR)={test_metrics['roc_auc_ovr']:.4f} | "
        f"LogLoss={test_metrics['log_loss']:.4f}"
    )
    print(f"\nModel   : {model_path.relative_to(PROJECT_ROOT)}")
    print(f"Metrik  : {metrics_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    for split_col in SPLIT_COLS:
        run_experiment(split_col)


if __name__ == "__main__":
    main()