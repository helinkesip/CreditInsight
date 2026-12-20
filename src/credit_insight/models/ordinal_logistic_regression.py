import json
import shutil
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


EXPERIMENT_NAME = "generalized_ordinal_max_iter_10000"
SOURCE_EXPERIMENT = "generalized_ordinal_polynomial_both"
TRAIN_FOLDS: list[int] | None = [2, 4]
MAX_ITER = 10000
ALPHA = 100.0
ORDINAL_MODE = "generalized"
USE_GRID_SEARCH = False
USE_POLYNOMIAL_FEATURES = True
POLYNOMIAL_MODE = "both"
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
    model_type = "Proportional Odds (cumulative logit)"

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

    @staticmethod
    def _likelihood(
        lower: np.ndarray, gap: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        upper = lower + gap
        poor, standard, good = y == 0, y == 1, y == 2
        separation = -np.expm1(-gap)
        standard_weights = sample_weight[standard]
        log_likelihood = (
            (sample_weight[poor] * log_expit(lower[poor])).sum()
            + (sample_weight[good] * log_expit(-upper[good])).sum()
            + (standard_weights * log_expit(upper[standard])).sum()
            + (standard_weights * log_expit(-lower[standard])).sum()
            + (standard_weights * np.log(separation[standard])).sum()
        )

        d_lower = np.zeros_like(lower)
        d_upper = np.zeros_like(upper)
        d_lower[poor] = -expit(-lower[poor])
        d_lower[standard] = expit(lower[standard])
        d_upper[standard] = -expit(-upper[standard])
        d_upper[good] = expit(upper[good])
        d_theta = sample_weight * (d_lower + d_upper)
        d_gap = sample_weight * d_upper
        d_gap[standard] -= standard_weights * np.exp(-gap[standard]) / separation[standard]
        return -float(log_likelihood), d_theta, d_gap

    def _objective(
        self, params: np.ndarray, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> tuple[float, np.ndarray]:
        w = params[:-2]
        theta, gap = params[-2:]
        lower = theta - X @ w
        loss, d_theta, d_gap = self._likelihood(lower, np.full_like(lower, gap), y, sample_weight)
        loss += 0.5 * self.alpha * (w @ w)
        gradient = np.empty_like(params)
        gradient[:-2] = self.alpha * w - X.T @ d_theta
        gradient[-2:] = d_theta.sum(), d_gap.sum()
        return float(loss), gradient

    def _initial(self, first: float, second: float) -> tuple[np.ndarray, list]:
        initial = np.zeros(self.n_features_in_ + 2)
        initial[-2:] = first, second - first
        return initial, [(None, None)] * (self.n_features_in_ + 1) + [(1e-8, None)]

    def _store_solution(self, params: np.ndarray) -> None:
        theta, gap = params[-2:]
        self.thresholds_ = np.array([theta, theta + gap])
        self.coef_ = params[:-2].copy()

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
        initial, bounds = self._initial(first, second)
        result = minimize(
            self._objective,
            initial,
            args=(X, y, sample_weight),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-12},
        )
        self._store_solution(result.x)
        if not np.isfinite(result.fun) or not self.thresholds_[0] < self.thresholds_[1]:
            raise ValueError("Geçersiz kayıp veya sıralanmamış eşikler.")
        self.converged_ = bool(result.success)
        self.optimization_message_ = str(result.message)
        self.n_iter_ = int(result.nit)
        return self

    def _logits(self, X: np.ndarray) -> tuple[np.ndarray, float | np.ndarray]:
        first, second = self.thresholds_
        return first - X @ self.coef_, second - first

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["coef_", "thresholds_"])
        X = validate_data(self, X, reset=False, dtype=np.float64)
        lower, gap = self._logits(X)
        upper = lower + gap
        middle = expit(upper) * expit(-lower) * (-np.expm1(-gap))
        probabilities = np.column_stack((expit(lower), middle, expit(-upper)))
        if np.any(gap <= 0) or (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0
        ):
            raise ValueError("Geçersiz sınıf olasılıkları.")
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GeneralizedOrdinalLogisticRegression(OrdinalLogisticRegression):
    model_type = "Constrained Generalized Ordered Logistic Regression"
    gap_floor = 1e-8
    binary_smoothing = 1e-3

    def __init__(
        self,
        geometry: dict[str, list],
        alpha: float = 100.0,
        max_iter: int = MAX_ITER,
        tol: float = 1e-4,
        class_weight: dict[int, float] | None = None,
    ):
        super().__init__(alpha, max_iter, tol, class_weight)
        self.geometry = geometry

    def _initial(self, first: float, second: float) -> tuple[np.ndarray, list]:
        self.numeric_ = np.asarray(self.geometry["numeric"])
        self.binary_ = np.asarray(self.geometry["binary"])
        self.products_ = np.asarray(self.geometry["products"])
        self.means_ = np.asarray(self.geometry["means"])
        self.scales_ = np.asarray(self.geometry["scales"])
        self.dimension_ = len(self.numeric_) + 1
        self.triangle_ = np.tril_indices(self.dimension_)
        self.factor_start_ = self.n_features_in_ + 1
        self.factor_end_ = self.factor_start_ + len(self.triangle_[0])
        initial = np.zeros(self.factor_end_ + len(self.binary_))
        initial[self.n_features_in_] = first
        factor = np.eye(self.dimension_) * 0.01
        factor[0, 0] = np.sqrt(second - first)
        initial[self.factor_start_:self.factor_end_] = factor[self.triangle_]
        return initial, [(None, None)] * len(initial)

    def _unpack(self, params: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        factor = np.zeros((self.dimension_, self.dimension_))
        factor[self.triangle_] = params[self.factor_start_:self.factor_end_]
        return (
            params[:self.n_features_in_], params[self.n_features_in_],
            factor, params[self.factor_end_:],
        )

    def _effective_gap(self, factor: np.ndarray, slopes: np.ndarray) -> tuple[float, np.ndarray]:
        gram = factor.T @ factor
        quadratic = gram[1:, 1:]
        pairs = np.triu_indices(len(self.numeric_), 1)
        products = np.concatenate((quadratic.diagonal(), 2 * quadratic[pairs]))
        delta = np.zeros(self.n_features_in_)
        delta[self.numeric_] = 2 * gram[0, 1:]
        delta[self.products_] = products * self.scales_
        delta[self.binary_] = slopes
        offsets = (np.hypot(slopes, self.binary_smoothing) - slopes) / 2
        intercept = self.gap_floor + gram[0, 0] + products @ self.means_ + offsets.sum()
        return float(intercept), delta

    def _gap(self, X: np.ndarray, factor: np.ndarray, slopes: np.ndarray) -> np.ndarray:
        z = X[:, self.numeric_]
        binary = X[:, self.binary_]
        if np.any((binary != 0) & (binary != 1)):
            raise ValueError("İkili özellikler yalnızca 0 veya 1 içermelidir.")
        projected = z @ factor[:, 1:].T + factor[:, 0]
        radius = np.hypot(slopes, self.binary_smoothing)
        contribution = binary @ ((radius + slopes) / 2) + (1 - binary) @ ((radius - slopes) / 2)
        return self.gap_floor + np.einsum("ij,ij->i", projected, projected) + contribution

    def _objective(
        self, params: np.ndarray, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray
    ) -> tuple[float, np.ndarray]:
        first, theta, factor, slopes = self._unpack(params)
        _, delta = self._effective_gap(factor, slopes)
        second = first - delta
        gap = self._gap(X, factor, slopes)
        loss, d_theta, d_gap = self._likelihood(theta - X @ first, gap, y, sample_weight)
        loss += 0.5 * self.alpha * (first @ first + second @ second)

        d_delta = X.T @ d_gap - self.alpha * second
        d_offset = d_gap.sum()
        d_products = d_delta[self.products_] * self.scales_ + d_offset * self.means_
        d_gram = np.empty((self.dimension_, self.dimension_))
        d_gram[0, 0] = d_offset
        d_gram[0, 1:] = d_gram[1:, 0] = d_delta[self.numeric_]
        block = d_gram[1:, 1:]
        n = len(self.numeric_)
        np.fill_diagonal(block, d_products[:n])
        i, j = np.triu_indices(n, 1)
        block[i, j] = block[j, i] = d_products[n:]
        d_offsets = (slopes / np.hypot(slopes, self.binary_smoothing) - 1) / 2
        gradient = np.empty_like(params)
        gradient[:self.n_features_in_] = self.alpha * (first + second) - X.T @ d_theta
        gradient[self.n_features_in_] = d_theta.sum()
        gradient[self.factor_start_:self.factor_end_] = (2 * factor @ d_gram)[self.triangle_]
        gradient[self.factor_end_:] = d_delta[self.binary_] + d_offset * d_offsets
        return float(loss), gradient

    def _store_solution(self, params: np.ndarray) -> None:
        first, theta, self.factor_, self.slopes_ = self._unpack(params)
        offset, delta = self._effective_gap(self.factor_, self.slopes_)
        self.thresholds_ = np.array([theta, theta + offset])
        self.coef_ = np.stack((first, first - delta))

    def _logits(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.thresholds_[0] - X @ self.coef_[0], self._gap(X, self.factor_, self.slopes_)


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


def polynomial_geometry(transformer: Pipeline) -> dict[str, list]:
    if not (USE_EXTENDED_STANDARDIZATION and USE_POLYNOMIAL_FEATURES and POLYNOMIAL_MODE == "both"):
        raise ValueError("Genelleştirilmiş model için 19 sayısal özellik ve both modu gereklidir.")
    expanded = transformer.named_steps["polynomial"]
    names = expanded.get_feature_names_out().tolist()
    numeric = [names.index(name) for name in polynomial_sources()]
    original = expanded.output_indices_["original"]
    binary = [i for i in range(original.start, original.stop) if i not in numeric]
    products, means, scales = [], [], []
    for branch in ("squared", "interactions"):
        scaler = expanded.named_transformers_[branch][-1]
        section = expanded.output_indices_[branch]
        products.extend(range(section.start, section.stop))
        means.extend(scaler.mean_.tolist())
        scales.extend(scaler.scale_.tolist())
    if (len(numeric), len(binary), len(products)) != (19, 40, 190):
        raise ValueError("Genelleştirilmiş model 19 sayısal, 40 ikili ve 190 polinom terimi gerektirir.")
    return dict(numeric=numeric, binary=binary, products=products, means=means, scales=scales)


def create_classifier(
    y_train: pd.Series, alpha: float, strength: float, transformer: Pipeline
) -> OrdinalLogisticRegression:
    weights = compute_fold_weights(y_train, strength) if USE_CLASS_WEIGHT else None
    if ORDINAL_MODE == "proportional":
        return OrdinalLogisticRegression(alpha=alpha, class_weight=weights)
    if ORDINAL_MODE == "generalized":
        return GeneralizedOrdinalLogisticRegression(
            polynomial_geometry(transformer), alpha=alpha, class_weight=weights
        )
    raise ValueError(f"Geçersiz ORDINAL_MODE: {ORDINAL_MODE}")


def predict_splits(
    model: Pipeline | OrdinalLogisticRegression, data: FoldData
) -> dict[str, pd.DataFrame]:
    return {
        split: build_predictions(
            model, data[f"X_{split}"], data[f"y_{split}"], data[f"{split}_groups"]
        )
        for split in ("train", "val")
    }


def train_fold(fold_number: int) -> tuple[Pipeline, dict[str, pd.DataFrame], dict[str, object]]:
    data, treatment = prepare_fold(fold_number)
    transformer = create_transformer()
    start = perf_counter()
    X_train = transformer.fit_transform(data["X_train"])
    classifier = create_classifier(data["y_train"], ALPHA, CLASS_WEIGHT_LAMBDA, transformer)
    classifier.fit(X_train, data["y_train"])
    elapsed = perf_counter() - start
    model = Pipeline([("transformer", transformer), ("classifier", classifier)])
    predictions = predict_splits(model, data)
    transformed_names = transformer.get_feature_names_out().tolist()
    polynomial_names = transformed_names[data["X_train"].shape[1]:]
    info = {
        "fold_number": fold_number,
        "ordinal_mode": ORDINAL_MODE,
        "model_type": classifier.model_type,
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
    if isinstance(classifier, GeneralizedOrdinalLogisticRegression):
        info.update(
            gap_parameterization="positive_quadratic_with_binary_offsets",
            gap_floor=classifier.gap_floor,
            binary_smoothing=classifier.binary_smoothing,
            effective_coefficients=classifier.coef_.tolist(),
            coefficient_count=classifier.coef_.size,
            parameter_count=classifier.coef_.size + 2,
            l2_penalty="both_effective_coefficient_vectors",
        )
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
            classifier = create_classifier(data["y_train"], alpha, strength, transformer)
            start = perf_counter()
            classifier.fit(data["X_train"], data["y_train"])
            elapsed = perf_counter() - start
            predictions = predict_splits(classifier, data)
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
        "ordinal_mode": ORDINAL_MODE,
        "model_type": classifier.model_type,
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


def verified_source_run(train_folds: list[int]) -> Path:
    if not train_folds or len(set(train_folds)) != len(train_folds) or not set(train_folds) <= set(FOLDS):
        raise ValueError("TRAIN_FOLDS, 1–5 arasında benzersiz fold numaraları içermelidir.")
    required = (
        "model.joblib", "train_predictions.csv", "val_predictions.csv",
        "training_info.json", "outlier_treatment.json",
    )
    candidates = (OUTPUT_DIR / SOURCE_EXPERIMENT).glob("[0-9]" * 8 + "_" + "[0-9]" * 6)
    for source in sorted(candidates, reverse=True):
        files = (source / f"F{fold}" / name for fold in FOLDS for name in required)
        if all(path.is_file() and path.stat().st_size > 0 for path in files):
            break
    else:
        raise FileNotFoundError(f"Tamamlanmış kaynak deney bulunamadı: {SOURCE_EXPERIMENT}")

    expected = {
        "experiment_name": SOURCE_EXPERIMENT,
        "timestamp": source.name,
        "ordinal_mode": ORDINAL_MODE,
        "model_type": GeneralizedOrdinalLogisticRegression.model_type,
        "gap_floor": GeneralizedOrdinalLogisticRegression.gap_floor,
        "binary_smoothing": GeneralizedOrdinalLogisticRegression.binary_smoothing,
        "feature_mode": FEATURE_MODE,
        "feature_count": 249,
        "classes": [0, 1, 2],
        "use_polynomial_features": USE_POLYNOMIAL_FEATURES,
        "polynomial_mode": POLYNOMIAL_MODE,
        "polynomial_source_features": polynomial_sources(),
        "use_extended_standardization": USE_EXTENDED_STANDARDIZATION,
        "standardized_features": EXTENDED_FEATURES,
        "use_outlier_treatment": USE_OUTLIER_TREATMENT,
        "use_class_weight": USE_CLASS_WEIGHT,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA,
    }
    params = {"alpha": ALPHA, "max_iter": 5000, "tol": 1e-4, "solver": "L-BFGS-B"}
    for fold in FOLDS:
        path = source / f"F{fold}" / "training_info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        treatment = info.get("outlier_treatment", {})
        for actual, reference in (
            (info, {**expected, "fold_number": fold}),
            (info.get("model_params", {}), params),
            (treatment, {"thresholds": THRESHOLDS, "history_methods": METHODS}),
        ):
            for key, value in reference.items():
                if actual.get(key) != value:
                    raise ValueError(f"{path}: uyumsuz kaynak ayarı: {key}")
        if fold not in train_folds and info.get("converged") is not True:
            raise ValueError(f"{path}: yakınsamayan fold kopyalanamaz.")
    return source


def main() -> None:
    source = None
    if not USE_GRID_SEARCH and TRAIN_FOLDS is not None:
        source = verified_source_run(TRAIN_FOLDS)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / ("ordinal_grid_search" if USE_GRID_SEARCH else EXPERIMENT_NAME) / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    if USE_GRID_SEARCH:
        run_grid_search(run_dir)
        return

    train_folds = list(FOLDS) if TRAIN_FOLDS is None else TRAIN_FOLDS
    copied = [fold for fold in FOLDS if fold not in train_folds]
    if source is not None:
        for fold in copied:
            shutil.copytree(source / f"F{fold}", run_dir / f"F{fold}")

    for fold_number in train_folds:
        model, predictions, info = train_fold(fold_number)
        info.update(experiment_name=EXPERIMENT_NAME, timestamp=timestamp)
        save_results(run_dir / f"F{fold_number}", model, predictions, info)
        status = "yakınsadı" if info["converged"] else info["optimization_message"]
        print(f"F{fold_number}: {status}, {info['n_iter']} iterasyon, {info['training_seconds']:.2f} sn")

    if source is not None:
        metadata = {
            "experiment_name": EXPERIMENT_NAME,
            "timestamp": timestamp,
            "source_experiment": SOURCE_EXPERIMENT,
            "source_timestamp": source.name,
            "retrained_folds": train_folds,
            "copied_folds": copied,
            "max_iter": MAX_ITER,
        }
        (run_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    from credit_insight.models.ordinal_logistic_regression import main as run_experiment

    run_experiment()
