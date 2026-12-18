"""Ordinal (proportional odds) lojistik regresyon deneyleri.

Kullanım: python src/models/ordinal_logistic_regression_train.py [deney ...]
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep
from src.models.evaluation import LABELS, NUMERIC, SEED, SPLITS, run_protocol

EXPERIMENTS = {
    "ordinal": {"class_weights": ("none",)},
    "ordinal_weighted": {"tune_thresholds": True},
    "ordinal_feature_engineering": {"use_feature_engineering": True},
    "ordinal_spline": {"use_spline_features": True, "tune_thresholds": True},
    "ordinal_bagging": {"use_spline_features": True, "use_balanced_bagging": True,
                        "tune_thresholds": True, "class_weights": ("none",)},
}
L2_GRID = (0.01, 0.1, 1.0, 10.0)
WEIGHT_OPTIONS = ("none", "balanced", "custom")
N_BAGGING_MODELS = 10
SPLINE_PARAMS = {"n_knots": 5, "degree": 3, "include_bias": False}
EXTRA_FEATURES = ("payment_share", "positive_equity")


class FinancialFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pti, dti, cltv = X.to_numpy(dtype=float, na_value=np.nan).T
        valid = np.isfinite(pti) & np.isfinite(dti) & (pti >= 0) & (dti > 0)
        share = np.divide(pti, dti, out=np.full_like(pti, np.nan), where=valid)
        equity = np.where(np.isfinite(cltv) & (cltv >= 0), (cltv < 100).astype(int), np.nan)
        return np.column_stack((share, equity))

    def get_feature_names_out(self, input_features=None):
        return np.array(EXTRA_FEATURES, dtype=object)


def training_weights(codes, class_weight):
    weights = {
        "none": np.ones(3),
        "balanced": len(codes) / (3 * np.bincount(codes, minlength=3)),
        "custom": np.array([1.5, 2.0, 1.0]),
    }[class_weight]
    sample_weight = weights[codes]
    return sample_weight / sample_weight.mean()


def objective(params, X, y, l2, sample_weight=None):
    if sample_weight is None:
        sample_weight = np.ones(len(y))
    beta, lower, gap = params[:-2], params[-2], params[-1]
    a = lower - X @ beta
    b = a + np.logaddexp(0, gap)  
    low, mid, high = y == 0, y == 1, y == 2
    
    log_likelihood = (
        (sample_weight[low] * log_expit(a[low])).sum()
        + (sample_weight[high] * log_expit(-b[high])).sum()
        + (sample_weight[mid] * (log_expit(b[mid]) + log_expit(-a[mid]) + log_expit(gap))).sum()
    )
    loss = -log_likelihood + 0.5 * l2 * (beta @ beta)
    fa, fb = expit(a), expit(b)
    shift_grad = sample_weight * np.where(low, fa - 1, np.where(mid, fa + fb - 1, fb))
    gap_grad = expit(gap) * (
        (sample_weight[mid] * (fb[mid] - 1)).sum() + (sample_weight[high] * fb[high]).sum()
    )
    gap_grad -= sample_weight[mid].sum() * expit(-gap)
    gradient = np.r_[-X.T @ shift_grad + l2 * beta, shift_grad.sum(), gap_grad]
    return loss, gradient


class OrdinalLogisticRegression:
    def __init__(self, l2, class_weight="none", seed=SEED):
        self.l2 = l2
        self.seed = seed
        self.class_weight = class_weight
        self.classes_ = np.array(LABELS)

    def fit(self, X, y):
        codes = np.array([LABELS.index(label) for label in y])
        if len(np.unique(codes)) != 3:
            raise ValueError("Eğitim kümesinde üç sınıf da bulunmalı.")
        sample_weight = training_weights(codes, self.class_weight or "none")
        initial = np.random.default_rng(self.seed).normal(0, 0.001, X.shape[1] + 2)
        result = minimize(
            objective, initial, args=(X, codes, self.l2, sample_weight), jac=True,
            method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-10},
        )
        self.coef_ = result.x[:-2]
        lower, gap = result.x[-2:]
        self.thresholds_ = np.array([lower, lower + np.logaddexp(0, gap)])
        self.n_iter_ = int(result.nit)
        self.message_ = str(result.message)
        self.converged_ = bool(
            result.success and np.isfinite(result.fun)
            and np.isfinite(result.x).all() and np.isfinite(result.jac).all()
            and self.thresholds_[0] < self.thresholds_[1]
        )
        return self

    def predict_proba(self, X):
        score = np.asarray(X) @ self.coef_
        a, b = self.thresholds_[:, None] - score
        return np.column_stack((expit(a), expit(b) - expit(a), expit(-b)))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BalancedOrdinalEnsemble:
    """Sınıf dengeli alt örneklemlerde eğitilen modellerin olasılık ortalaması."""

    def __init__(self, l2, n_models=N_BAGGING_MODELS, seed=SEED):
        self.l2 = l2
        self.n_models = n_models
        self.seed = seed
        self.models = []
        self.classes_ = np.array(LABELS)
        self.decision_thresholds = None

    def fit(self, X, y):
        groups = [np.flatnonzero(y == label) for label in LABELS]
        size = min(map(len, groups))
        if not size:
            raise ValueError("Eğitim kümesinde üç sınıf da bulunmalı.")
        self.models = []
        for seed in range(self.seed, self.seed + self.n_models):
            rng = np.random.default_rng(seed)
            indices = np.concatenate([rng.choice(g, size, replace=False) for g in groups])
            rng.shuffle(indices)
            model = OrdinalLogisticRegression(self.l2, seed=seed)
            self.models.append(model.fit(X[indices], y[indices]))
        self.samples_per_class_ = size
        self.converged_ = all(model.converged_ for model in self.models)
        return self

    def predict_proba(self, X):
        return np.mean([model.predict_proba(X) for model in self.models], axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        if self.decision_thresholds is None:
            return self.classes_[probabilities.argmax(axis=1)]
        scores = probabilities @ np.arange(3)
        return self.classes_[np.searchsorted(self.decision_thresholds, scores, side="right")]


def build_transformer(use_spline_features, use_feature_engineering=False):
    transformer = prep.build_preprocessor(
        "linear_mlp", NUMERIC, use_polynomial_features=not use_spline_features
    )
    if use_spline_features:
        transformer.set_params(num=make_pipeline(
            SimpleImputer(strategy="median"), SplineTransformer(**SPLINE_PARAMS), StandardScaler()
        ))
    if use_feature_engineering:
        extra = make_pipeline(
            FinancialFeatures(), SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
        )
        transformer.transformers.append(("extra", extra, ["pti", "dti", "cltv"]))
    return transformer


def build_candidates(class_weights=WEIGHT_OPTIONS, use_balanced_bagging=False):
    if use_balanced_bagging:
        return [({"l2": l2}, BalancedOrdinalEnsemble(l2)) for l2 in L2_GRID]
    return [
        ({"class_weight": weight, "l2": l2}, OrdinalLogisticRegression(l2, weight))
        for weight, l2 in product(class_weights, L2_GRID)
    ]


def describe(model, feature_names):
    if isinstance(model, BalancedOrdinalEnsemble):
        return {"n_models": model.n_models, "samples_per_class": model.samples_per_class_,
                "n_iter_": [member.n_iter_ for member in model.models]}
    return {"n_iter_": model.n_iter_, "model_thresholds": model.thresholds_.tolist()}


def run_experiment(df, split, experiment):
    options = {"use_spline_features": False, "use_feature_engineering": False,
               "use_balanced_bagging": False, "tune_thresholds": False,
               "class_weights": WEIGHT_OPTIONS, **EXPERIMENTS[experiment]}
    config = {
        "model": ("BalancedOrdinalEnsemble" if options["use_balanced_bagging"]
                  else "OrdinalLogisticRegression"),
        "use_polynomial_features": not options["use_spline_features"], **options,
        "spline_params": SPLINE_PARAMS if options["use_spline_features"] else None,
    }
    return run_protocol(
        df, split, experiment,
        build_transformer(options["use_spline_features"], options["use_feature_engineering"]),
        build_candidates(options["class_weights"], options["use_balanced_bagging"]),
        config, describe, tune_thresholds=options["tune_thresholds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", metavar="deney",
                        help=f"Varsayılan: hepsi ({', '.join(EXPERIMENTS)})")
    selected = parser.parse_args().experiments or list(EXPERIMENTS)
    if unknown := set(selected) - set(EXPERIMENTS):
        parser.error(f"Bilinmeyen deney: {sorted(unknown)}")
    df = prep.load_modeling_dataset(root=ROOT)
    for experiment, split in product(selected, SPLITS):
        run_experiment(df, split, experiment)


if __name__ == "__main__":
    # Modelin __main__ yerine modül yoluyla kaydedilmesi için yeniden içe aktarılır.
    from src.models.ordinal_logistic_regression_train import main as train

    train()
