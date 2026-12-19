import json
import warnings
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from credit_insight.data.cv_loader import load_fold


EXPERIMENT_NAME = "extended_standardization_balanced"
USE_EXTENDED_STANDARDIZATION = True
EXTENDED_FEATURES = [
    "Age",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Num_Credit_Inquiries",
    "Credit_History_Age",
    "Total_Accounts",
    "Unique_Loan_Types",
]
OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "LogisticRegression"
MODEL_PARAMS = {
    "solver": "lbfgs",
    "alpha": 1.0,
    "l1_ratio": 0.0,
    "max_iter": 5000,
    "tol": 1e-4,
    "class_weight": "balanced",
    "random_state": 42,
}


Model = LogisticRegression | Pipeline


def create_model() -> Model:
    classifier = LogisticRegression(**MODEL_PARAMS)
    if not USE_EXTENDED_STANDARDIZATION:
        return classifier

    transformer = ColumnTransformer(
        [("scale", StandardScaler(), EXTENDED_FEATURES)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([("transformer", transformer), ("classifier", classifier)])


def build_predictions(
    model: Model, X: pd.DataFrame, y: pd.Series, groups: pd.DataFrame
) -> pd.DataFrame:
    predictions = groups[["Source_Row", "Customer_ID"]].copy()
    predictions["y_true"] = y.to_numpy()
    predictions["y_pred"] = model.predict(X)
    probabilities = model.predict_proba(X)
    for index, label in enumerate(model.classes_):
        predictions[f"proba_{label}"] = probabilities[:, index]
    return predictions


def train_fold(
    fold_number: int,
) -> tuple[Model, dict[str, pd.DataFrame], dict[str, object]]:
    data = load_fold(fold_number)
    model = create_model()

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(data["X_train"], data["y_train"])
        elapsed = perf_counter() - start

    convergence_warnings = []
    for warning in captured:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warnings.append(str(warning.message))
        else:
            warnings.showwarning(
                warning.message, warning.category, warning.filename, warning.lineno
            )

    predictions = {
        split: build_predictions(
            model, data[f"X_{split}"], data[f"y_{split}"], data[f"{split}_groups"]
        )
        for split in ("train", "val")
    }

    feature_names = data["X_train"].columns.tolist()
    if isinstance(model, Pipeline):
        classifier = model.named_steps["classifier"]
        transformed_names = model.named_steps["transformer"].get_feature_names_out().tolist()
    else:
        classifier = model
        transformed_names = feature_names

    training_info = {
        "fold_number": fold_number,
        "sklearn_version": sklearn.__version__,
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "standardized_features": EXTENDED_FEATURES if USE_EXTENDED_STANDARDIZATION else [],
        "feature_count": classifier.n_features_in_,
        "feature_names": feature_names,
        "transformed_feature_names": transformed_names,
        "classes": classifier.classes_.tolist(),
        "model_params": classifier.get_params(),
        "train_samples": len(data["X_train"]),
        "val_samples": len(data["X_val"]),
        "n_iter": int(classifier.n_iter_[0]),
        "converged": not convergence_warnings,
        "convergence_warnings": convergence_warnings,
        "training_seconds": elapsed,
    }
    return model, predictions, training_info


def json_default(value: object) -> object:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def save_results(
    fold_dir: Path,
    model: Model,
    predictions: dict[str, pd.DataFrame],
    training_info: dict[str, object],
) -> None:
    fold_dir.mkdir(exist_ok=False)
    joblib.dump(model, fold_dir / "model.joblib")
    for split, frame in predictions.items():
        frame.to_csv(fold_dir / f"{split}_predictions.csv", index=False)
    (fold_dir / "training_info.json").write_text(
        json.dumps(training_info, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / EXPERIMENT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    for fold_number in range(1, 6):
        model, predictions, info = train_fold(fold_number)
        info.update(experiment_name=EXPERIMENT_NAME, timestamp=timestamp)
        save_results(run_dir / f"F{fold_number}", model, predictions, info)
        status = "yakınsadı" if info["converged"] else "yakınsama uyarısı"
        print(f"F{fold_number}: {status}, {info['n_iter']} iterasyon, {info['training_seconds']:.2f} sn")


if __name__ == "__main__":
    main()
