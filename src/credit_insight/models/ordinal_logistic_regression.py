import json
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Self

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from credit_insight.data.cv_loader import load_fold
from credit_insight.models.logistic_regression import (
    EXTENDED_FEATURES,
    PRE_SCALED_FEATURES,
    build_predictions,
    compute_fold_weights,
    evaluate_predictions,
    json_default,
    polynomial_feature_name,
    save_results,
    summarize_grid,
)
from credit_insight.preprocessing.outlier_treatment import (
    METHODS,
    THRESHOLDS,
    correct_outliers,
    reliable_observations,
)


EXPERIMENT_NAME = "ordinal_polynomial_interactions"
USE_GRID_SEARCH = False
USE_POLYNOMIAL_FEATURES = True
POLYNOMIAL_MODE = "interactions"
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
LAMBDA_GRID = [0.25, 0.40, 0.50, 0.60, 0.75]
FOLDS = range(1, 6)
USE_CLASS_WEIGHT = True
CLASS_WEIGHT_LAMBDA = 0.60
USE_EXTENDED_STANDARDIZATION = True
USE_OUTLIER_TREATMENT = True
FEATURE_MODE = "all"
OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "LogisticRegression"


class OrdinalLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        alpha: float = 100.0,
        max_iter: int = 5000,
        tol: float = 1e-4,
        class_weight: dict[int, float] | None = None,
    ):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight

    def _objective(
        self, params: np.ndarray, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> tuple[float, np.ndarray]:
        w = params[:-2]
        theta, gap = params[-2:]
        lower = theta - X @ w
        upper = lower + gap
        poor, standard, good = y == 0, y == 1, y == 2
        separation = -np.expm1(-gap)
        standard_weights = sample_weight[standard]
        standard_mass = standard_weights.sum()
        log_likelihood = (
            (sample_weight[poor] * log_expit(lower[poor])).sum()
            + (sample_weight[good] * log_expit(-upper[good])).sum()
            + (standard_weights * log_expit(upper[standard])).sum()
            + (standard_weights * log_expit(-lower[standard])).sum()
            + standard_mass * np.log(separation)
        )
        loss = -log_likelihood + 0.5 * self.alpha * (w @ w)

        d_lower = np.zeros_like(lower)
        d_upper = np.zeros_like(upper)
        d_lower[poor] = -expit(-lower[poor])
        d_lower[standard] = expit(lower[standard])
        d_upper[standard] = -expit(-upper[standard])
        d_upper[good] = expit(upper[good])
        d_theta = sample_weight * (d_lower + d_upper)
        d_gap = (sample_weight * d_upper).sum() - standard_mass * np.exp(-gap) / separation
        gradient = np.empty_like(params)
        gradient[:-2] = self.alpha * w - X.T @ d_theta
        gradient[-2:] = d_theta.sum(), d_gap
        return float(loss), gradient

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        X, y = validate_data(self, X, y, dtype=np.float64)
        classes, counts = np.unique(y, return_counts=True)
        if not np.array_equal(classes, [0, 1, 2]):
            raise ValueError("Eğitim etiketleri 0, 1 ve 2 olmalıdır.")
        self.classes_ = np.arange(3)
        sample_weight = np.ones(len(y))
        if self.class_weight is not None:
            weights = np.array([self.class_weight[label] for label in self.classes_])
            sample_weight = weights[y.astype(int)]
        first, second = logit(counts.cumsum()[:2] / len(y))
        initial = np.zeros(self.n_features_in_ + 2)
        initial[-2:] = first, second - first
        result = minimize(
            self._objective,
            initial,
            args=(X, y, sample_weight),
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None)] * (self.n_features_in_ + 1) + [(1e-8, None)],
            options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-12},
        )
        theta, gap = result.x[-2:]
        self.thresholds_ = np.array([theta, theta + gap])
        if not np.isfinite(result.fun) or not self.thresholds_[0] < self.thresholds_[1]:
            raise ValueError("Geçersiz kayıp veya sıralanmamış eşikler.")
        self.coef_ = result.x[:-2].copy()
        self.converged_ = bool(result.success)
        self.optimization_message_ = str(result.message)
        self.n_iter_ = int(result.nit)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["coef_", "thresholds_"])
        X = validate_data(self, X, reset=False, dtype=np.float64)
        score = X @ self.coef_
        first, second = self.thresholds_
        lower, upper = first - score, second - score
        middle = expit(upper) * expit(-lower) * (-np.expm1(first - second))
        probabilities = np.column_stack((expit(lower), middle, expit(-upper)))
        if (probabilities < 0).any() or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0
        ):
            raise ValueError("Geçersiz sınıf olasılıkları.")
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


FoldData = dict[str, pd.DataFrame | pd.Series]


def prepare_fold(fold_number: int) -> tuple[FoldData, dict[str, object]]:
    data = load_fold(fold_number)
    if not USE_OUTLIER_TREATMENT:
        return data, {}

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
    return data, {
        "thresholds": THRESHOLDS,
        "history_methods": METHODS,
        "training_medians": training_medians,
        "counts": counts,
    }


def polynomial_sources() -> list[str]:
    if not USE_POLYNOMIAL_FEATURES:
        return []
    return PRE_SCALED_FEATURES + (EXTENDED_FEATURES if USE_EXTENDED_STANDARDIZATION else [])


def create_transformer() -> Pipeline:
    standardized = EXTENDED_FEATURES if USE_EXTENDED_STANDARDIZATION else []
    scaler = ColumnTransformer(
        [("scale", StandardScaler(), standardized)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    steps = [("scale_inputs", scaler)]
    if USE_POLYNOMIAL_FEATURES:
        if POLYNOMIAL_MODE not in ("squared", "interactions", "both"):
            raise ValueError(f"Geçersiz POLYNOMIAL_MODE: {POLYNOMIAL_MODE}")
        scaler.set_output(transform="pandas")
        sources = polynomial_sources()
        branches = [("original", "passthrough", slice(None))]
        if POLYNOMIAL_MODE in ("squared", "both"):
            square = FunctionTransformer(np.square, validate=True, feature_names_out="one-to-one")
            branches.append(("squared", make_pipeline(square, StandardScaler()), sources))
        if POLYNOMIAL_MODE in ("interactions", "both"):
            pairs = PolynomialFeatures(degree=(2, 2), interaction_only=True, include_bias=False)
            branches.append(("interactions", make_pipeline(pairs, StandardScaler()), sources))
        expanded = ColumnTransformer(branches, verbose_feature_names_out=polynomial_feature_name)
        steps.append(("polynomial", expanded))
    return Pipeline(steps)


def create_classifier(
    y_train: pd.Series, alpha: float, strength: float
) -> OrdinalLogisticRegression:
    weights = compute_fold_weights(y_train, strength) if USE_CLASS_WEIGHT else None
    return OrdinalLogisticRegression(alpha=alpha, class_weight=weights)


def fit_and_predict(
    model: Pipeline | OrdinalLogisticRegression, data: FoldData
) -> tuple[dict[str, pd.DataFrame], float]:
    start = perf_counter()
    model.fit(data["X_train"], data["y_train"])
    elapsed = perf_counter() - start
    predictions = {
        split: build_predictions(
            model, data[f"X_{split}"], data[f"y_{split}"], data[f"{split}_groups"]
        )
        for split in ("train", "val")
    }
    return predictions, elapsed


def train_fold(fold_number: int) -> tuple[Pipeline, dict[str, pd.DataFrame], dict[str, object]]:
    data, treatment = prepare_fold(fold_number)
    transformer = create_transformer()
    classifier = create_classifier(data["y_train"], 100.0, CLASS_WEIGHT_LAMBDA)
    model = Pipeline([("transformer", transformer), ("classifier", classifier)])
    predictions, elapsed = fit_and_predict(model, data)
    transformed_names = transformer.get_feature_names_out().tolist()
    polynomial_names = transformed_names[data["X_train"].shape[1]:]
    info = {
        "fold_number": fold_number,
        "model_type": "Proportional Odds (cumulative logit)",
        "thresholds": classifier.thresholds_.tolist(),
        "use_outlier_treatment": USE_OUTLIER_TREATMENT,
        "outlier_treatment": treatment,
        "sklearn_version": sklearn.__version__,
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "feature_mode": FEATURE_MODE,
        "excluded_features": [],
        "standardized_features": EXTENDED_FEATURES if USE_EXTENDED_STANDARDIZATION else [],
        "feature_count": classifier.n_features_in_,
        "feature_names": data["X_train"].columns.tolist(),
        "transformed_feature_names": transformed_names,
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "polynomial_mode": POLYNOMIAL_MODE if USE_POLYNOMIAL_FEATURES else None,
        "polynomial_feature_count": len(polynomial_names),
        "polynomial_feature_names": polynomial_names,
        "polynomial_source_features": polynomial_sources(),
        "classes": classifier.classes_.tolist(),
        "model_params": {**classifier.get_params(), "solver": "L-BFGS-B"},
        "use_class_weight": USE_CLASS_WEIGHT,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA if USE_CLASS_WEIGHT else None,
        "class_weights": classifier.class_weight,
        "train_samples": len(data["X_train"]),
        "val_samples": len(data["X_val"]),
        "n_iter": classifier.n_iter_,
        "converged": classifier.converged_,
        "optimization_message": classifier.optimization_message_,
        "convergence_warnings": [] if classifier.converged_ else [classifier.optimization_message_],
        "training_seconds": elapsed,
    }
    return model, predictions, info


def evaluate_ordinal(predictions: dict[str, pd.DataFrame]) -> dict[str, float]:
    val = predictions["val"]
    actual, predicted = val["y_true"], val["y_pred"]
    return {
        **evaluate_predictions(predictions),
        "mae": mean_absolute_error(actual, predicted),
        "qwk": cohen_kappa_score(actual, predicted, labels=[0, 1, 2], weights="quadratic"),
        "good_to_poor_rate": (predicted[actual == 2] == 0).mean(),
        "two_step_error": (actual.sub(predicted).abs() == 2).mean(),
    }


def run_grid_search(run_dir: Path) -> None:
    combinations = list(product(ALPHA_GRID, LAMBDA_GRID))
    rows = []
    treatments = {}
    for fold in FOLDS:
        data, treatments[f"F{fold}"] = prepare_fold(fold)
        transformer = create_transformer().set_output(transform="pandas")
        data["X_train"] = transformer.fit_transform(data["X_train"])
        data["X_val"] = transformer.transform(data["X_val"])
        for alpha, strength in combinations:
            classifier = create_classifier(data["y_train"], alpha, strength)
            predictions, elapsed = fit_and_predict(classifier, data)
            rows.append({
                "alpha": alpha,
                "lambda": strength,
                "fold": fold,
                **evaluate_ordinal(predictions),
                "n_iter": classifier.n_iter_,
                "converged": classifier.converged_,
                "training_seconds": elapsed,
            })
        print(f"F{fold} tamamlandı ({len(rows)}/{len(FOLDS) * len(combinations)})")

    results = pd.DataFrame(rows)
    summary = summarize_grid(results)
    results.to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "grid_results.csv", index=False)

    eligible = summary[summary["converged_folds"] == len(FOLDS)]
    report = {
        "experiment_name": "ordinal_grid_search",
        "timestamp": run_dir.name,
        "model_type": "Proportional Odds (cumulative logit)",
        "sklearn_version": sklearn.__version__,
        "alpha_grid": ALPHA_GRID,
        "lambda_grid": LAMBDA_GRID,
        "folds": list(FOLDS),
        "use_class_weight": USE_CLASS_WEIGHT,
        "fixed_params": {
            "solver": "L-BFGS-B",
            "max_iter": classifier.max_iter,
            "tol": classifier.tol,
        },
        "feature_mode": FEATURE_MODE,
        "feature_count": classifier.n_features_in_,
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "polynomial_mode": POLYNOMIAL_MODE if USE_POLYNOMIAL_FEATURES else None,
        "standardized_features": EXTENDED_FEATURES if USE_EXTENDED_STANDARDIZATION else [],
        "use_outlier_treatment": USE_OUTLIER_TREATMENT,
        "outlier_treatment": treatments,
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
    run_dir = OUTPUT_DIR / ("ordinal_grid_search" if USE_GRID_SEARCH else EXPERIMENT_NAME) / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    if USE_GRID_SEARCH:
        run_grid_search(run_dir)
        return

    for fold_number in FOLDS:
        model, predictions, info = train_fold(fold_number)
        info.update(experiment_name=EXPERIMENT_NAME, timestamp=timestamp)
        save_results(run_dir / f"F{fold_number}", model, predictions, info)
        status = "yakınsadı" if info["converged"] else info["optimization_message"]
        print(f"F{fold_number}: {status}, {info['n_iter']} iterasyon, {info['training_seconds']:.2f} sn")


if __name__ == "__main__":
    from credit_insight.models.ordinal_logistic_regression import main as run_experiment

    run_experiment()
