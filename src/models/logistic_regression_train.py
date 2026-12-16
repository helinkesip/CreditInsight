from __future__ import annotations

import json
import sys
import warnings
from itertools import product
from pathlib import Path
from datetime import datetime
from time import sleep

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import ConvergenceWarning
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
USE_POLYNOMIAL_FEATURES = True
USE_REGULARIZATION_SEARCH = True
L1_RATIOS = (0.0, 0.5, 1.0)
REG_WEIGHTS = ("none", "balanced", "custom_1.5_2_1")
RANDOM_STATE = 42
CLASS_LABELS = list(prep.CLASS_LABELS)


def load_data(split_col: str) -> dict:
    df = prep.load_modeling_dataset(root=PROJECT_ROOT)
    data = prep.prepare_experiment_data(
        df=df,
        split_col=split_col,
        model_family=MODEL_FAMILY,
        numeric_features=("term", "cltv", "dti", "pti", "pmms"),
        use_polynomial_features=USE_POLYNOMIAL_FEATURES,
    )
    return data

C_GRID = (0.01, 1.0, 10.0) if USE_REGULARIZATION_SEARCH else (0.01, 0.1, 1.0, 10.0)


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


def fit_candidate(config, X_train, y_train, X_val, y_val):
    index, ((_, cw), c, ratio) = config
    legacy_penalty = tuple(map(int, sklearn_version.split(".")[:2])) < (1, 8)
    kind = {0.0: "L2", 1.0: "L1"}.get(ratio, "Elastic Net")
    options = {}
    if USE_REGULARIZATION_SEARCH:
        options["l1_ratio"] = ratio
        if legacy_penalty:
            options["penalty"] = "elasticnet"
    model = LogisticRegression(
        C=c,
        class_weight=cw,
        solver="saga" if USE_REGULARIZATION_SEARCH else "lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
        **options,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    convergence_warnings = []
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warnings.append(str(warning.message))
        else:
            warnings.warn(warning.message, stacklevel=2)
    diagnostics = {
        "solver": model.solver,
        "regularization": kind,
        "l1_ratio": ratio,
        "n_iter_": model.n_iter_.tolist(),
        "zero_coefficients": int(np.count_nonzero(model.coef_ == 0)),
        "converged": not convergence_warnings and int(model.n_iter_.max()) < model.max_iter,
        "convergence_warnings": convergence_warnings,
    }
    val_metrics = evaluate_model(model, X_val, y_val)

    return index, model, diagnostics, val_metrics


def tune_model(data: dict, progress=None) -> tuple[LogisticRegression, dict, list[dict]]:
    weight_options = {
        "none": None,
        "balanced": data["class_weights"],
        "custom_1_1.5_1": {"Düşük": 1.0, "Orta": 1.5, "Yüksek": 1.0},
        "custom_1_2_1": {"Düşük": 1.0, "Orta": 2.0, "Yüksek": 1.0},
        "custom_1.5_2_1": {"Düşük": 1.5, "Orta": 2.0, "Yüksek": 1.0},
        "custom_1.5_3_1": {"Düşük": 1.5, "Orta": 3.0, "Yüksek": 1.0},
        "custom_2_3_1": {"Düşük": 2.0, "Orta": 3.0, "Yüksek": 1.0},
    }
    history: list[dict] = []
    best_model: LogisticRegression | None = None
    best_cfg: dict = {}
    best_score = -1.0

    ratios = L1_RATIOS if USE_REGULARIZATION_SEARCH else (0.0,)
    if USE_REGULARIZATION_SEARCH:
        weight_options = {key: weight_options[key] for key in REG_WEIGHTS}
    configs = list(product(weight_options.items(), C_GRID, ratios))
    inputs = data["X_train"], data["y_train"], data["X_val"], data["y_val"]

    if USE_REGULARIZATION_SEARCH:
        with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
            completed = joblib.Parallel(n_jobs=4, return_as="generator_unordered", batch_size=1)(
                joblib.delayed(fit_candidate)(config, *inputs) for config in enumerate(configs)
            )
            results = {}
            for index, model, diagnostics, metrics in completed:
                results[index] = model, diagnostics, metrics
                if progress is not None:
                    progress.update()
        # Eşit puanlarda seçim tamamlanma sırasından etkilenmesin.
        ordered = (results[i] for i in range(len(configs)))
    else:
        ordered = (fit_candidate(config, *inputs)[1:] for config in enumerate(configs))

    for ((w_name, _), c, ratio), (model, diagnostics, val_metrics) in zip(configs, ordered):
        history.append({
            **diagnostics,
            "class_weight": w_name,
            "C": c,
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_middle_f1": round(val_metrics["report"]["Orta"]["f1-score"], 4),
            "val_middle_recall": round(val_metrics["report"]["Orta"]["recall"], 4),
            "val_roc_auc_ovr": round(val_metrics["roc_auc_ovr"], 4),
            "val_log_loss": round(val_metrics["log_loss"], 4),
        })

        if diagnostics["converged"] and val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            best_model = model
            best_cfg = {"class_weight": w_name, "C": c, "val_metrics": val_metrics,
                        "diagnostics": diagnostics}

    if best_model is None:
        raise RuntimeError("Yakınsama kontrolünü geçen model yok. max_iter değerini kontrol edin.")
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



def run_experiment(split_col: str, progress=None) -> None:
    data = load_data(split_col)
    best_model, best_cfg, history = tune_model(data, progress)

    summary = {
        "model": "LogisticRegression",
        "split": split_col,
        "model_family": MODEL_FAMILY,
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "use_regularization_search": USE_REGULARIZATION_SEARCH,
        "best_params": {
            **best_cfg["diagnostics"],
            "class_weight": best_cfg["class_weight"],
            "class_weight_values": best_model.class_weight,
            "C": best_cfg["C"],
        },
        "tuning_history": history,
        "validation_metrics": best_cfg["val_metrics"],
        "test_evaluated": False,
        "top_coefficients": extract_top_coefficients(
            best_model, data["feature_names"]
        ),
    }

    model_path, metrics_path = save_artifacts(best_model, data, summary)
    val = best_cfg["val_metrics"]

    print(f"\n--- {split_col} | Doğrulama Taraması ---")
    print(pd.DataFrame(history).to_string(index=False))
    print(
        f"\nEn iyi ayar: C={best_cfg['C']}, "
        f"regularization={best_cfg['diagnostics']['regularization']}, "
        f"l1_ratio={best_cfg['diagnostics']['l1_ratio']}, "
        f"class_weight={best_cfg['class_weight']}"
    )
    print(
        f"Validation: Macro-F1={val['macro_f1']:.4f} | "
        f"Orta F1={val['report']['Orta']['f1-score']:.4f} | "
        f"Orta Recall={val['report']['Orta']['recall']:.4f}"
    )
    print(f"\nModel  : {model_path.relative_to(PROJECT_ROOT)}")
    print(f"Metrik : {metrics_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    if not USE_REGULARIZATION_SEARCH:
        for split_col in SPLIT_COLS:
            run_experiment(split_col)
        return

    from tqdm import tqdm

    total = len(SPLIT_COLS) * len(REG_WEIGHTS) * len(C_GRID) * len(L1_RATIOS)
    with tqdm(total=total, unit="model", bar_format="{desc} {n_fmt}/{total_fmt} |{bar}| {elapsed} geçen, {remaining} kalan") as progress:
        for split_col in SPLIT_COLS:
            progress.set_description(split_col)
            run_experiment(split_col, progress)


if __name__ == "__main__":
    main()
