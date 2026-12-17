import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from time import sleep

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep
from src.models.logistic_regression_train import evaluate_model

LABELS = ["Düşük", "Orta", "Yüksek"]
L2_GRID = (0.01, 0.1, 1.0, 10.0)
WEIGHT_OPTIONS = ("none", "balanced", "custom")
SEED = 42
USE_FEATURE_ENGINEERING = False
USE_SPLINE_FEATURES = True
USE_BALANCED_BAGGING = True
BAGGING_L2 = {"split_A": 0.1, "split_B": 1.0}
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


def prepare_data(df, split):
    numeric = ("term", "cltv", "dti", "pti", "pmms")
    subset = df.loc[df[split].isin(["Eğitim", "Doğrulama"])]
    X, nums, flags, cats = prep.clean_features(subset, numeric_features=numeric)
    train = subset[split].eq("Eğitim")
    transformer = prep.build_preprocessor(
        "linear_mlp", nums, cats, flags, use_polynomial_features=not USE_SPLINE_FEATURES
    )
    if USE_SPLINE_FEATURES:
        transformer.set_params(num=make_pipeline(
            SimpleImputer(strategy="median"), SplineTransformer(**SPLINE_PARAMS), StandardScaler()
        ))
    if USE_FEATURE_ENGINEERING:
        extra = make_pipeline(
            FinancialFeatures(), SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
        )
        transformer.transformers.append(("extra", extra, ["pti", "dti", "cltv"]))
    X_train = transformer.fit_transform(X.loc[train])
    return {
        "X_train": X_train, "X_val": transformer.transform(X.loc[~train]),
        "y_train": subset.loc[train, prep.TARGET_COL],
        "y_val": subset.loc[~train, prep.TARGET_COL],
        "preprocessor": transformer, "feature_names": list(transformer.get_feature_names_out()),
    }


class BalancedOrdinalEnsemble:
    def __init__(self, models):
        self.models = models
        self.classes_ = np.array(LABELS)
        self.decision_thresholds = None

    def predict_proba(self, X):
        return np.mean([model.predict_proba(X) for model in self.models], axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        if self.decision_thresholds is None:
            return self.classes_[probabilities.argmax(axis=1)]
        scores = probabilities @ np.arange(3)
        return self.classes_[np.searchsorted(self.decision_thresholds, scores, side="right")]


def run_bagging(data, split):
    from src.models.ordinal_threshold_optimization import optimize_thresholds

    y = data["y_train"].to_numpy()
    groups = [np.flatnonzero(y == label) for label in LABELS]
    size = min(map(len, groups))
    if not size:
        raise ValueError("Eğitim kümesinde üç sınıf da bulunmalı.")
    models, history = [], []
    for i in tqdm(range(10), desc=split, unit="model"):
        seed = SEED + i
        rng = np.random.default_rng(seed)
        indices = np.concatenate([rng.choice(g, size, replace=False) for g in groups])
        rng.shuffle(indices)
        model = OrdinalLogisticRegression(BAGGING_L2[split], class_weight=None, seed=seed)
        model.fit(data["X_train"][indices], y[indices])
        history.append({"seed": seed, "n_iter_": model.n_iter_, "converged": model.converged_,
                        "message": model.message_})
        if not model.converged_:
            raise RuntimeError(f"{split} seed={seed} yakınsamadı: {model.message_}")
        models.append(model)

    ensemble = BalancedOrdinalEnsemble(models)
    X_val, y_val = data["X_val"], data["y_val"].to_numpy()

    def evaluate():
        metrics = evaluate_model(ensemble, X_val, y_val)
        metrics["quadratic_weighted_kappa"] = float(cohen_kappa_score(
            y_val, ensemble.predict(X_val), labels=LABELS, weights="quadratic"
        ))
        return metrics

    reference = evaluate()
    scores = ensemble.predict_proba(X_val) @ np.arange(3)
    ensemble.decision_thresholds = optimize_thresholds(scores, y_val)
    summary = {
        "model": "BalancedOrdinalEnsemble", "split": split, "classes": LABELS,
        "use_balanced_bagging": True, "use_spline_features": True,
        "spline_params": SPLINE_PARAMS, "use_polynomial_features": False,
        "use_feature_engineering": False, "random_state": SEED, "test_evaluated": False,
        "best_params": {"class_weight": None, "l2": BAGGING_L2[split],
                        "n_models": len(models), "samples_per_class": size, "replace": False},
        "members": history, "decision_score": "P(Orta) + 2 * P(Yüksek)",
        "decision_thresholds": ensemble.decision_thresholds,
        "argmax_validation_metrics": reference, "validation_metrics": evaluate(),
    }
    save_run(data, ensemble, summary)


def run_experiment(df, split):
    if USE_BALANCED_BAGGING and (not USE_SPLINE_FEATURES or USE_FEATURE_ENGINEERING):
        raise ValueError("Bagging için spline açık, ek özellikler kapalı olmalı.")
    data = prepare_data(df, split)
    if USE_BALANCED_BAGGING:
        return run_bagging(data, split)
    X_val, y_val = data["X_val"], data["y_val"]
    history, best_model, best_metrics = [], None, None
    grid = list(product(WEIGHT_OPTIONS, L2_GRID))
    for weight, l2 in tqdm(grid, desc=split, unit="model"):
        model = OrdinalLogisticRegression(l2, weight).fit(data["X_train"], data["y_train"])
        row = {"class_weight": weight, "l2": l2, "n_iter_": model.n_iter_, "converged": model.converged_,
               "message": model.message_}
        history.append(row)
        if not model.converged_:
            tqdm.write(f"{split} {weight} λ={l2} yakınsamadı: {model.message_}")
            continue
        metrics = evaluate_model(model, X_val, y_val)
        metrics["quadratic_weighted_kappa"] = float(cohen_kappa_score(
            y_val, model.predict(X_val), labels=LABELS, weights="quadratic"
        ))
        row.update({f"val_{k}": v for k, v in metrics.items() if isinstance(v, float)})
        row["val_middle_f1"] = metrics["report"]["Orta"]["f1-score"]
        row["val_middle_recall"] = metrics["report"]["Orta"]["recall"]
        if best_metrics is None or metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_model, best_metrics = model, metrics

    if best_model is None:
        raise RuntimeError(f"{split} için yakınsayan model yok.")
    summary = {
        "model": "OrdinalLogisticRegression", "split": split, "classes": LABELS,
        "model_family": "linear_mlp", "use_polynomial_features": not USE_SPLINE_FEATURES,
        "use_spline_features": USE_SPLINE_FEATURES,
        "spline_params": SPLINE_PARAMS if USE_SPLINE_FEATURES else None,
        "use_feature_engineering": USE_FEATURE_ENGINEERING,
        "engineered_features": list(EXTRA_FEATURES) if USE_FEATURE_ENGINEERING else [],
        "random_state": SEED, "test_evaluated": False,
        "best_params": {"class_weight": best_model.class_weight,
                        "l2": best_model.l2, "n_iter_": best_model.n_iter_,
                        "thresholds": best_model.thresholds_.tolist()},
        "tuning_history": history, "validation_metrics": best_metrics,
    }
    save_run(data, best_model, summary)


def save_run(data, best_model, summary):
    split = summary["split"]
    folder = ROOT / "outputs/models/ordinal_logistic_regression"
    if summary.get("use_balanced_bagging"):
        folder /= "balanced_bagging"
    folder /= split
    while True:
        run = folder / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        try:
            run.mkdir(parents=True)
            break
        except FileExistsError:
            sleep(0.1)
    joblib.dump({
        "model": best_model, "classes": LABELS, "preprocessor": data["preprocessor"],
        "feature_names": data["feature_names"],
    }, run / "model.joblib")
    (run / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{split} | λ={summary['best_params']['l2']} | "
          f"Macro-F1={summary['validation_metrics']['macro_f1']:.4f} | {run}")


def main():
    df = prep.load_modeling_dataset(root=ROOT)
    for split in ("split_A", "split_B"):
        run_experiment(df, split)


if __name__ == "__main__":
    from src.models.ordinal_logistic_regression_train import main as train

    train()
