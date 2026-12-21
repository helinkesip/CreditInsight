import hashlib
import json
import warnings
from collections.abc import Iterator
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from credit_insight.data.cv_loader import CV_DIR, load_fold, validate_fold
from credit_insight.preprocessing.credit_score_features import TARGET
from credit_insight.preprocessing.shared_outlier_pipeline import OutlierFeaturePreprocessor
from credit_insight.preprocessing.outlier_treatment import (
    KEYS,
    METHODS,
    PANEL_PATH,
    THRESHOLDS,
    correct_outliers,
    reliable_observations,
)


EXPERIMENT_NAME = "polynomial_14b_shared_cv"
USE_SHARED_CV = True
REFERENCE_MACRO_F1 = 0.6307705832907822
USE_POLYNOMIAL_FEATURES = True
POLYNOMIAL_MODE = "both"
USE_OUTLIER_TREATMENT = False
FEATURE_MODE = "all"
RATIO_FEATURES = ["Debt_to_Annual_Income", "EMI_to_Salary", "Investment_to_Salary"]
PRE_SCALED_FEATURES = [
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    *RATIO_FEATURES,
]
EXCLUDED_FEATURES = {
    "all": [],
    "no_ratios": RATIO_FEATURES,
    "no_ratios_no_total": [*RATIO_FEATURES, "Total_Accounts"],
}
CLASS_WEIGHT_LAMBDA = 0.70
USE_GRID_SEARCH = False
ALPHA_GRID = [2000, 5000, 10000]
LAMBDA_GRID = [0.55, 0.60, 0.65, 0.70]
FOLDS = range(1, 6)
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
    "alpha": 2000.0,
    "l1_ratio": 0.0,
    "max_iter": 5000,
    "tol": 1e-4,
    "class_weight": "partial",
    "random_state": 42,
}


Model = LogisticRegression | Pipeline
FoldData = dict[str, pd.DataFrame | pd.Series]


def select_features(data: FoldData) -> FoldData:
    if FEATURE_MODE not in EXCLUDED_FEATURES:
        raise ValueError(f"Geçersiz FEATURE_MODE: {FEATURE_MODE}")

    columns = data["X_train"].columns
    if not columns.equals(data["X_val"].columns):
        raise ValueError("Eğitim ve doğrulama sütunları veya sıraları farklı.")
    if len(columns) != 59 or not columns.is_unique:
        raise ValueError("59 benzersiz giriş özelliği bekleniyor.")
    missing = set(RATIO_FEATURES + EXTENDED_FEATURES).difference(columns)
    if missing:
        raise ValueError(f"Eksik özellikler: {sorted(missing)}")

    excluded = EXCLUDED_FEATURES[FEATURE_MODE]
    if not excluded:
        return data
    return {
        **data,
        "X_train": data["X_train"].drop(columns=excluded),
        "X_val": data["X_val"].drop(columns=excluded),
    }


def compute_fold_weights(y_train: pd.Series, strength: float) -> dict[int, float]:
    classes = np.unique(y_train)
    balanced = compute_class_weight("balanced", classes=classes, y=y_train.to_numpy())
    weights = 1 + strength * (balanced - 1)
    return dict(zip(classes.tolist(), weights.tolist()))


def polynomial_feature_name(transformer: str, feature: str) -> str:
    if transformer == "interactions":
        return feature.replace(" ", "_x_")
    return f"{feature}_squared" if transformer == "squared" else feature


def create_model(
    class_weight: dict[int, float] | str | None,
    alpha: float,
    standardized_features: list[str],
    polynomial_sources: list[str],
) -> Model:
    params = {**MODEL_PARAMS, "class_weight": class_weight, "alpha": alpha}
    classifier = LogisticRegression(**params)
    if not USE_EXTENDED_STANDARDIZATION and not polynomial_sources:
        return classifier

    transformer = ColumnTransformer(
        [("scale", StandardScaler(), standardized_features)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    steps = [("transformer", transformer)]
    if polynomial_sources:
        transformer.set_output(transform="pandas")
        generators = {
            "squared": FunctionTransformer(np.square, validate=True, feature_names_out="one-to-one"),
            "interactions": PolynomialFeatures(
                degree=(2, 2), interaction_only=True, include_bias=False
            ),
        }
        if POLYNOMIAL_MODE not in (*generators, "both"):
            raise ValueError(f"Geçersiz POLYNOMIAL_MODE: {POLYNOMIAL_MODE}")
        branches = [("original", "passthrough", slice(None))]
        for name, generator in generators.items():
            if POLYNOMIAL_MODE in (name, "both"):
                branch = Pipeline([("generate", generator), ("scale", StandardScaler())])
                branches.append((name, branch, polynomial_sources))
        polynomial = ColumnTransformer(
            branches,
            verbose_feature_names_out=polynomial_feature_name,
        )
        steps.append(("polynomial", polynomial))
    return Pipeline([*steps, ("classifier", classifier)])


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


def prepare_fold(fold_number: int) -> tuple[FoldData, dict[str, object]]:
    data = load_fold(fold_number)
    if not USE_OUTLIER_TREATMENT:
        return select_features(data), {}

    train = reliable_observations(data["X_train"], data["train_groups"])
    medians = train[list(THRESHOLDS)].median()
    if medians.isna().any():
        raise ValueError(f"F{fold_number}: Güvenilir eğitim medyanı hesaplanamadı.")
    training_medians = medians.to_dict()
    val = reliable_observations(data["X_val"], data["val_groups"])
    counts = {}
    for split, observations in (("train", train), ("val", val)):
        key = f"X_{split}"
        data[key], counts[split] = correct_outliers(data[key], observations, training_medians)

    return select_features(data), {
        "thresholds": THRESHOLDS,
        "history_methods": METHODS,
        "training_medians": training_medians,
        "counts": counts,
    }


def train_fold(
    fold_number: int,
    prepared: tuple[FoldData, dict[str, object]] | None = None,
    *,
    alpha: float = MODEL_PARAMS["alpha"],
    strength: float | None = None,
) -> tuple[Model, dict[str, pd.DataFrame], dict[str, object]]:
    data, treatment = prepare_fold(fold_number) if prepared is None else prepared
    feature_names = data["X_train"].columns.tolist()
    standardized_features = (
        [name for name in EXTENDED_FEATURES if name in feature_names]
        if USE_EXTENDED_STANDARDIZATION else []
    )
    polynomial_sources = []
    if USE_POLYNOMIAL_FEATURES:
        excluded = EXCLUDED_FEATURES[FEATURE_MODE]
        polynomial_sources = [
            name for name in PRE_SCALED_FEATURES + standardized_features if name not in excluded
        ]
    mode = MODEL_PARAMS["class_weight"] if strength is None else "partial"
    if strength is None:
        strength = {"partial": CLASS_WEIGHT_LAMBDA, "balanced": 1.0}.get(mode)
    weights = compute_fold_weights(data["y_train"], strength) if strength is not None else None
    model = create_model(
        weights if mode == "partial" else mode, alpha, standardized_features, polynomial_sources
    )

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

    if isinstance(model, Pipeline):
        classifier = model.named_steps["classifier"]
        transformed_names = model[:-1].get_feature_names_out().tolist()
    else:
        classifier = model
        transformed_names = feature_names

    polynomial_names = transformed_names[len(feature_names):]
    training_info = {
        "fold_number": fold_number,
        "use_outlier_treatment": USE_OUTLIER_TREATMENT,
        "outlier_treatment": treatment,
        "sklearn_version": sklearn.__version__,
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "feature_mode": FEATURE_MODE,
        "excluded_features": EXCLUDED_FEATURES[FEATURE_MODE],
        "standardized_features": standardized_features,
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "polynomial_mode": POLYNOMIAL_MODE if polynomial_sources else None,
        "polynomial_feature_count": len(polynomial_names),
        "polynomial_feature_names": polynomial_names,
        "polynomial_source_features": polynomial_sources,
        "polynomial_transform": {
            "squared": "square_then_standard_scale",
            "interactions": "pairwise_products_then_standard_scale",
            "both": "squares_and_pairwise_products_then_standard_scale",
        }.get(POLYNOMIAL_MODE) if polynomial_sources else None,
        "feature_count": classifier.n_features_in_,
        "feature_names": feature_names,
        "transformed_feature_names": transformed_names,
        "classes": classifier.classes_.tolist(),
        "model_params": classifier.get_params(),
        "class_weight_lambda": strength,
        "class_weights": weights,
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
    if training_info["use_outlier_treatment"]:
        (fold_dir / "outlier_treatment.json").write_text(
            json.dumps(training_info["outlier_treatment"], indent=2, default=json_default),
            encoding="utf-8",
        )
    for split, frame in predictions.items():
        frame.to_csv(fold_dir / f"{split}_predictions.csv", index=False)
    (fold_dir / "training_info.json").write_text(
        json.dumps(training_info, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def evaluate_predictions(predictions: dict[str, pd.DataFrame]) -> dict[str, float]:
    train = predictions["train"]
    val = predictions["val"]
    y_true, y_pred = val["y_true"], val["y_pred"]
    labels = [0, 1, 2]
    probabilities = val[[f"proba_{label}" for label in labels]].to_numpy()
    train_f1 = f1_score(train["y_true"], train["y_pred"], average="macro")
    val_f1 = f1_score(y_true, y_pred, average="macro")
    recalls = recall_score(y_true, y_pred, labels=labels, average=None)
    return {
        "train_macro_f1": train_f1,
        "val_macro_f1": val_f1,
        "f1_gap": train_f1 - val_f1,
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recalls.mean(),
        "roc_auc_ovr_macro": roc_auc_score(
            y_true, probabilities, labels=labels, multi_class="ovr", average="macro"
        ),
        "log_loss": log_loss(y_true, probabilities, labels=labels),
        "poor_recall": recalls[0],
        "standard_recall": recalls[1],
        "good_recall": recalls[2],
        "poor_to_good_rate": (y_pred[y_true == 0] == 2).mean(),
    }


def summarize_grid(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["alpha", "lambda"])
    columns = results.columns.drop(["alpha", "lambda", "fold", "converged"])
    metrics = grouped[columns.tolist()]
    summary = metrics.mean().add_suffix("_mean").join(metrics.std(ddof=1).add_suffix("_std"))
    summary["converged_folds"] = grouped["converged"].sum()
    return summary.reset_index().sort_values(
        ["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]
    )


def shared_folds() -> Iterator[tuple[int, tuple[FoldData, dict[str, object]]]]:
    path = OUTPUT_DIR.parent / "CreditScore_Preprocessing/10_Data_Cleaning/cleaning_results/cleaning_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    with PANEL_PATH.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["parquet_sha256"]["train"]:
            raise ValueError("Temiz eğitim verisi SHA-256 doğrulaması başarısız.")
        stream.seek(0)
        panel = pd.read_parquet(stream).set_index("Source_Row", drop=False, verify_integrity=True)
    if len(panel) != 70000:
        raise ValueError("70.000 eğitim kaydı bekleniyor.")
    seen = set()
    for fold in FOLDS:
        folder = CV_DIR / f"F{fold}"
        config = json.loads((folder / "pipeline_metadata.json").read_text(encoding="utf-8"))
        frames, targets, groups = {}, {}, {}
        for split in ("train", "val"):
            keys = pd.read_parquet(folder / f"{split}_groups.parquet", columns=KEYS).reset_index(drop=True)
            frame = panel.loc[keys.Source_Row].reset_index(drop=True)
            if not keys.Source_Row.is_unique or not np.array_equal(frame[KEYS].to_numpy(), keys.to_numpy()):
                raise ValueError(f"F{fold}: {split} kayıt anahtarları uyuşmuyor.")
            groups[split] = keys
            targets[split] = keys[["Source_Row"]].assign(Credit_Score=frame.pop("Credit_Score").map(TARGET))
            frames[split] = frame
        held = set(groups["val"].Source_Row)
        if (
            seen & held
            or len(frames["train"]) + len(held) != len(panel)
            or groups["train"].Customer_ID.isin(groups["val"].Customer_ID).any()
        ):
            raise ValueError(f"F{fold}: geçersiz müşteri ayrımı veya tekrarlı OOF kaydı.")
        seen.update(held)
        pipeline = OutlierFeaturePreprocessor(
            metadata, hybrid_fields=tuple(config["Frozen_Hybrid_Choices"]), version="scaled"
        ).fit_cleaned(frames["train"])
        features = {key: pipeline.transform_cleaned(frame) for key, frame in frames.items()}
        validate_fold(
            features["train"], targets["train"], features["val"], targets["val"],
            groups["train"], groups["val"], config["Features"],
        )
        data = {}
        for split in frames:
            data[f"X_{split}"] = features[split]
            data[f"y_{split}"] = targets[split]["Credit_Score"]
            data[f"{split}_groups"] = groups[split]
        yield fold, (select_features(data), pipeline.outliers_.metadata())
    if len(seen) != len(panel):
        raise ValueError("OOF kapsamı eksik.")


def run_grid_search(run_dir: Path) -> None:
    combinations = (
        [(MODEL_PARAMS["alpha"], CLASS_WEIGHT_LAMBDA)] if USE_SHARED_CV
        else list(product(ALPHA_GRID, LAMBDA_GRID))
    )
    folds = shared_folds() if USE_SHARED_CV else ((fold, prepare_fold(fold)) for fold in FOLDS)
    oof = []
    rows = []
    for fold, prepared in folds:
        for alpha, strength in combinations:
            _, predictions, info = train_fold(fold, prepared, alpha=alpha, strength=strength)
            if USE_POLYNOMIAL_FEATURES and POLYNOMIAL_MODE == "both" and FEATURE_MODE == "all":
                names = info["polynomial_feature_names"]
                if (
                    info["feature_count"] != 249
                    or len(set(names)) != 190
                    or sum(name.endswith("_squared") for name in names) != 19
                    or sum("_x_" in name for name in names) != 171
                ):
                    raise ValueError(f"F{fold}: 59 orijinal, 19 kare ve 171 etkileşim bekleniyor.")
            if USE_SHARED_CV:
                oof.append(predictions["val"].assign(fold=fold))
            rows.append({
                "alpha": alpha,
                "lambda": strength,
                "fold": fold,
                **evaluate_predictions(predictions),
                "n_iter": info["n_iter"],
                "converged": info["converged"],
                "training_seconds": info["training_seconds"],
            })
        print(f"F{fold} tamamlandı ({len(rows)}/{len(FOLDS) * len(combinations)})")

    results = pd.DataFrame(rows)
    summary = summarize_grid(results)
    results.to_csv(run_dir / "fold_results.csv", index=False)
    if USE_SHARED_CV:
        score = float(summary.iloc[0]["val_macro_f1_mean"])
        delta = score - REFERENCE_MACRO_F1
        summary.assign(reference_macro_f1=REFERENCE_MACRO_F1, macro_f1_delta=delta).to_csv(
            run_dir / "summary.csv", index=False
        )
        pd.concat(oof, ignore_index=True).sort_values("Source_Row").to_csv(
            run_dir / "oof_predictions.csv", index=False
        )
        print(f"Macro F1: {score:.6f} | Deney 14B: {REFERENCE_MACRO_F1:.6f} | Fark: {delta:+.6f}")
        return
    summary.to_csv(run_dir / "grid_results.csv", index=False)

    eligible = summary[summary["converged_folds"] == len(FOLDS)]
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "feature_count": info["feature_count"],
        "use_outlier_treatment": USE_OUTLIER_TREATMENT,
        "timestamp": run_dir.name,
        "sklearn_version": sklearn.__version__,
        "alpha_grid": ALPHA_GRID,
        "lambda_grid": LAMBDA_GRID,
        "folds": list(FOLDS),
        "fixed_params": {
            key: value for key, value in MODEL_PARAMS.items() if key not in ("alpha", "class_weight")
        },
        "class_weight": "partial",
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "feature_mode": FEATURE_MODE,
        "excluded_features": EXCLUDED_FEATURES[FEATURE_MODE],
        "standardized_features": info["standardized_features"],
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "polynomial_mode": info["polynomial_mode"],
        "polynomial_feature_count": info["polynomial_feature_count"],
        "polynomial_feature_names": info["polynomial_feature_names"],
        "selection_metric": "val_macro_f1_mean",
        "tie_breaker": "min_val_macro_f1_std",
        "best_params": None,
        "performance": None,
    }
    if eligible.empty:
        report["warning"] = "Tüm fold'larda yakınsayan kombinasyon yok. Seçim yapılmadı."
        warnings.warn(report["warning"], RuntimeWarning)
    else:
        best = eligible.head(1).to_dict(orient="records")[0]
        report["best_params"] = {key: best.pop(key) for key in ("alpha", "lambda")}
        report["performance"] = best
        print(f"En iyi kombinasyon: {report['best_params']}, Macro F1={best['val_macro_f1_mean']:.6f}")

    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8"
    )


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / EXPERIMENT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    if USE_SHARED_CV or USE_GRID_SEARCH:
        run_grid_search(run_dir)
        return

    for fold_number in FOLDS:
        model, predictions, info = train_fold(fold_number)
        info.update(experiment_name=EXPERIMENT_NAME, timestamp=timestamp)
        save_results(run_dir / f"F{fold_number}", model, predictions, info)
        status = "yakınsadı" if info["converged"] else "yakınsama uyarısı"
        print(f"F{fold_number}: {status}, {info['n_iter']} iterasyon, {info['training_seconds']:.2f} sn")


if __name__ == "__main__":
    from credit_insight.models.logistic_regression import main as run_experiment

    run_experiment()
