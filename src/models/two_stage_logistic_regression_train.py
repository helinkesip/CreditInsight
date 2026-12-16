import json
import sys
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path
from time import sleep

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep
from src.models.logistic_regression_train import evaluate_model

LABELS = ["Düşük", "Orta", "Yüksek"]
GRID = tuple(product((0.01, 0.1, 1.0, 10.0), (None, "balanced")))
SEED = 42


def combine(high, middle):
    # middle = P(Orta | Yüksek değil)
    return np.column_stack(((1 - high) * (1 - middle), (1 - high) * middle, high))


class TwoStageLogisticRegression:
    def __init__(self, stage1, stage2):
        self.stage1 = stage1
        self.stage2 = stage2
        self.classes_ = np.array(LABELS)

    def predict_proba(self, X):
        return combine(self.stage1.predict_proba(X)[:, 1], self.stage2.predict_proba(X)[:, 1])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fit_stage(X, target, X_val, description):
    candidates = []
    for c, weight in tqdm(GRID, desc=description, unit="model"):
        model = LogisticRegression(C=c, class_weight=weight, solver="lbfgs",
                                   max_iter=1000, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(X, target)
            except ConvergenceWarning as error:
                tqdm.write(f"{description} C={c}, weight={weight}: {error}")
                continue
        params = {"C": c, "class_weight": weight or "none", "n_iter_": model.n_iter_.tolist()}
        candidates.append((model, params, model.predict_proba(X_val)[:, 1]))
    if not candidates:
        raise RuntimeError(f"{description} için yakınsayan model yok.")
    return candidates


def run_experiment(df, split):
    data = prep.prepare_experiment_data(
        df, split_col=split, model_family="linear_mlp",
        numeric_features=("term", "cltv", "dti", "pti", "pmms"),
        use_polynomial_features=True,
    )
    X, y = data["X_train"], data["y_train"].to_numpy()
    X_val, y_val = data["X_val"], data["y_val"]
    if set(y) != set(LABELS):
        raise ValueError("Eğitim sınıfları beklenen üç etiketle eşleşmiyor.")
    other = y != "Yüksek"
    first = fit_stage(X, ~other, X_val, f"{split} | Yüksek")
    second = fit_stage(X[other], y[other] == "Orta", X_val, f"{split} | Orta")

    history = []
    best_score = -1.0
    for (m1, p1, high), (m2, p2, middle) in product(first, second):
        prediction = np.array(LABELS)[combine(high, middle).argmax(axis=1)]
        score = float(f1_score(y_val, prediction, labels=LABELS, average="macro", zero_division=0))
        params = {"stage1": p1, "stage2": p2}
        history.append({**params, "val_macro_f1": score})
        if score > best_score:
            best_score, best_params = score, params
            best_model = TwoStageLogisticRegression(m1, m2)

    metrics = evaluate_model(best_model, X_val, y_val)
    metrics["quadratic_weighted_kappa"] = float(cohen_kappa_score(
        y_val, best_model.predict(X_val), labels=LABELS, weights="quadratic"
    ))
    summary = {
        "model": "TwoStageLogisticRegression", "split": split, "classes": LABELS,
        "model_family": "linear_mlp", "use_polynomial_features": True,
        "solver": "lbfgs", "random_state": SEED, "test_evaluated": False,
        "best_params": best_params, "tuning_history": history, "validation_metrics": metrics,
    }
    folder = ROOT / "outputs/models/two_stage_logistic_regression" / split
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
    tqdm.write(f"{split} | Macro-F1={best_score:.4f} | {run}")


def main():
    df = prep.load_modeling_dataset(root=ROOT)
    for split in ("split_A", "split_B"):
        run_experiment(df, split)


if __name__ == "__main__":
    from src.models.two_stage_logistic_regression_train import main as train

    train()
