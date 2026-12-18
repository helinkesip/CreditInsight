"""İki aşamalı lojistik regresyon: önce Yüksek/Diğer, sonra Düşük/Orta."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep
from src.models.evaluation import LABELS, NUMERIC, SEED, SPLITS, run_protocol

GRID = tuple(product((0.01, 0.1, 1.0, 10.0), (None, "balanced")))


def combine(high, middle):
    # middle = P(Orta | Yüksek değil)
    return np.column_stack(((1 - high) * (1 - middle), (1 - high) * middle, high))


class TwoStageLogisticRegression:
    def __init__(self, stage1, stage2):
        self.stage1 = stage1
        self.stage2 = stage2
        self.classes_ = np.array(LABELS)

    def fit(self, X, y):
        other = y != "Yüksek"
        self.stage1.fit(X, ~other)
        self.stage2.fit(X[other], y[other] == "Orta")
        return self

    def predict_proba(self, X):
        return combine(self.stage1.predict_proba(X)[:, 1], self.stage2.predict_proba(X)[:, 1])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_candidates():
    def stage(c, weight):
        return LogisticRegression(C=c, class_weight=weight, max_iter=1000, random_state=SEED)

    return [
        ({"stage1": {"C": c1, "class_weight": w1 or "none"},
          "stage2": {"C": c2, "class_weight": w2 or "none"}},
         TwoStageLogisticRegression(stage(c1, w1), stage(c2, w2)))
        for (c1, w1), (c2, w2) in product(GRID, GRID)
    ]


def main():
    df = prep.load_modeling_dataset(root=ROOT)
    preprocessor = prep.build_preprocessor("linear_mlp", NUMERIC, use_polynomial_features=True)
    for split in SPLITS:
        run_protocol(
            df, split, "two_stage", preprocessor, build_candidates(),
            {"model": "TwoStageLogisticRegression", "use_polynomial_features": True},
        )


if __name__ == "__main__":
    # Modelin __main__ yerine modül yoluyla kaydedilmesi için yeniden içe aktarılır.
    from src.models.two_stage_logistic_regression_train import main as train

    train()
