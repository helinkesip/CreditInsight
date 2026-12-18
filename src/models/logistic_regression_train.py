"""Çok sınıflı lojistik regresyon deneyleri.

Kullanım: python src/models/logistic_regression_train.py [deney ...]
"""

from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocessing as prep
from src.models.evaluation import NUMERIC, SEED, SPLITS, run_protocol

EXPERIMENTS = {
    # Baseline, ilk deneydeki gibi LTV içerir ve yalnızca none/balanced dener.
    "lr_baseline": {"use_polynomial_features": False, "use_regularization_search": False,
                    "numeric_features": ("term", "ltv", "cltv", "dti", "pti", "pmms"),
                    "class_weights": ("none", "balanced")},
    "lr_polynomial": {"use_polynomial_features": True, "use_regularization_search": False},
    "lr_regularization": {"use_polynomial_features": True, "use_regularization_search": True},
}
CLASS_WEIGHTS = {
    "none": None,
    "balanced": "balanced",  # Her katta yalnızca o katın eğitim verisinden hesaplanır.
    "custom_1_1.5_1": {"Düşük": 1.0, "Orta": 1.5, "Yüksek": 1.0},
    "custom_1_2_1": {"Düşük": 1.0, "Orta": 2.0, "Yüksek": 1.0},
    "custom_1.5_2_1": {"Düşük": 1.5, "Orta": 2.0, "Yüksek": 1.0},
    "custom_1.5_3_1": {"Düşük": 1.5, "Orta": 3.0, "Yüksek": 1.0},
    "custom_2_3_1": {"Düşük": 2.0, "Orta": 3.0, "Yüksek": 1.0},
}
C_GRID = (0.01, 0.1, 1.0, 10.0)
REG_WEIGHTS = ("none", "balanced", "custom_1.5_2_1")
REG_C_GRID = (0.01, 1.0, 10.0)
L1_RATIOS = (0.0, 0.5, 1.0)


def build_candidates(
    use_regularization_search: bool, class_weights: tuple[str, ...] = tuple(CLASS_WEIGHTS),
) -> list[tuple[dict, LogisticRegression]]:
    if not use_regularization_search:
        return [
            ({"class_weight": name, "C": c},
             LogisticRegression(C=c, class_weight=CLASS_WEIGHTS[name], max_iter=1000,
                                random_state=SEED))
            for name, c in product(class_weights, C_GRID)
        ]
    legacy_penalty = tuple(map(int, sklearn_version.split(".")[:2])) < (1, 8)
    options = {"penalty": "elasticnet"} if legacy_penalty else {}
    return [
        ({"class_weight": name, "C": c, "l1_ratio": ratio},
         LogisticRegression(C=c, class_weight=CLASS_WEIGHTS[name], l1_ratio=ratio,
                            solver="saga", max_iter=1000, random_state=SEED, **options))
        for name, c, ratio in product(REG_WEIGHTS, REG_C_GRID, L1_RATIOS)
    ]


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


def describe(model: LogisticRegression, feature_names: list[str]) -> dict:
    return {
        "n_iter_": model.n_iter_.tolist(),
        "zero_coefficients": int((model.coef_ == 0).sum()),
        "top_coefficients": extract_top_coefficients(model, feature_names),
    }


def run_experiment(df: pd.DataFrame, split: str, experiment: str) -> dict:
    options = {"numeric_features": NUMERIC, "class_weights": tuple(CLASS_WEIGHTS),
               **EXPERIMENTS[experiment]}
    if options["use_regularization_search"]:
        options["class_weights"] = REG_WEIGHTS
    preprocessor = prep.build_preprocessor(
        "linear_mlp", options["numeric_features"],
        use_polynomial_features=options["use_polynomial_features"],
    )
    return run_protocol(
        df, split, experiment, preprocessor,
        build_candidates(options["use_regularization_search"], options["class_weights"]),
        {"model": "LogisticRegression", **options}, describe,
        numeric_features=options["numeric_features"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", metavar="deney",
                        help=f"Varsayılan: hepsi ({', '.join(EXPERIMENTS)})")
    selected = parser.parse_args().experiments or list(EXPERIMENTS)
    if unknown := set(selected) - set(EXPERIMENTS):
        parser.error(f"Bilinmeyen deney: {sorted(unknown)}")
    df = prep.load_modeling_dataset(root=PROJECT_ROOT)
    for experiment, split in product(selected, SPLITS):
        run_experiment(df, split, experiment)


if __name__ == "__main__":
    main()
