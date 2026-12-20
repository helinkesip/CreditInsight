import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    log_loss,
    mean_absolute_error,
    precision_recall_fscore_support,
    roc_auc_score,
)


OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "LogisticRegression"
MULTINOMIAL = OUTPUT_DIR / "polynomial_best_alpha2000_lambda070" / "oof_predictions.csv"
ORDINAL = OUTPUT_DIR / "ordinal_polynomial_both" / "20261220_120609"
LABELS = [0, 1, 2]
PROBAS = [f"proba_{label}" for label in LABELS]
FOLDS = range(1, 6)


def read_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        usecols=["Source_Row", "Customer_ID", "y_true", *PROBAS],
        dtype={"Source_Row": "int64", "Customer_ID": "string", "y_true": "int64"},
    ).set_index("Source_Row", verify_integrity=True)


def validate_probabilities(values: np.ndarray) -> None:
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Olasılıklar sonlu ve [0, 1] aralığında olmalıdır.")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Satır olasılıkları toplamı 1 olmalıdır.")


def load_predictions() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    multinomial = read_predictions(MULTINOMIAL)
    parts = []
    for fold in FOLDS:
        folder = ORDINAL / f"F{fold}"
        info = json.loads((folder / "training_info.json").read_text(encoding="utf-8"))
        if (
            info["fold_number"] != fold
            or info["model_params"]["alpha"] != 100
            or info["class_weight_lambda"] != 0.60
            or info["feature_count"] != 249
            or info["classes"] != LABELS
            or info["polynomial_mode"] != "both"
        ):
            raise ValueError(f"F{fold}: Ordinal model yapılandırması uyumsuz.")
        part = read_predictions(folder / "val_predictions.csv")
        if len(part) != info["val_samples"] or set(part["y_true"]) != set(LABELS):
            raise ValueError(f"F{fold}: Kayıt sayısı veya hedef sınıfları geçersiz.")
        parts.append(part.assign(fold=fold))

    ordinal = pd.concat(parts, verify_integrity=True)
    if len(ordinal) != 70_000 or len(multinomial) != 70_000:
        raise ValueError("Her model için 70.000 benzersiz Source_Row gereklidir.")
    if not multinomial.index.isin(ordinal.index).all():
        raise ValueError("Source_Row kümeleri eşleşmiyor.")
    ordinal = ordinal.loc[multinomial.index]
    if ordinal["Customer_ID"].fillna("").str.strip().eq("").any():
        raise ValueError("Eksik Customer_ID bulundu.")
    for column in ("Customer_ID", "y_true"):
        if not ordinal[column].equals(multinomial[column]):
            raise ValueError(f"Source_Row bazında {column} eşleşmiyor.")

    multi = multinomial[PROBAS].to_numpy(dtype=float)
    ordered = ordinal[PROBAS].to_numpy(dtype=float)
    validate_probabilities(multi)
    validate_probabilities(ordered)
    return ordinal[["Customer_ID", "y_true", "fold"]].copy(), multi, ordered


def blend(multi: np.ndarray, ordered: np.ndarray, w: float) -> np.ndarray:
    probabilities = w * multi + (1 - w) * ordered
    validate_probabilities(probabilities)
    return probabilities


def evaluate_fold(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=LABELS, average=None, zero_division=0
    )
    return {
        "val_macro_f1": f1.mean(),
        "accuracy": accuracy_score(y, predicted),
        "weighted_f1": np.average(f1, weights=support),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "roc_auc_ovr_macro": roc_auc_score(
            y, probabilities, labels=LABELS, multi_class="ovr", average="macro"
        ),
        "log_loss": log_loss(y, probabilities, labels=LABELS),
        "mae": mean_absolute_error(y, predicted),
        "qwk": cohen_kappa_score(y, predicted, labels=LABELS, weights="quadratic"),
        "poor_recall": recall[0],
        "standard_recall": recall[1],
        "good_recall": recall[2],
        "poor_to_good_rate": (predicted[y == 0] == 2).mean(),
        "good_to_poor_rate": (predicted[y == 2] == 0).mean(),
    }


def main() -> None:
    oof, multi, ordered = load_predictions()
    y = oof["y_true"].to_numpy()
    rows = []
    for step in range(11):
        w = step / 10
        probabilities = blend(multi, ordered, w)
        for fold in FOLDS:
            mask = oof["fold"].to_numpy() == fold
            rows.append({
                "w_multinomial": w,
                "w_ordinal": 1 - w,
                "fold": fold,
                **evaluate_fold(y[mask], probabilities[mask]),
            })

    results = pd.DataFrame(rows)
    weights = ["w_multinomial", "w_ordinal"]
    grouped = results.drop(columns="fold").groupby(weights)
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary = summary.reset_index().sort_values(
        ["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]
    )
    best = summary.iloc[0].to_dict()
    params = {key: best.pop(key) for key in weights}
    probabilities = blend(multi, ordered, params["w_multinomial"])
    oof["y_pred"] = probabilities.argmax(axis=1)
    oof[PROBAS] = probabilities

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / "hybrid_soft_voting" / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    results.to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "voting_results.csv", index=False)
    oof.to_csv(run_dir / "best_oof_predictions.csv", index=True)
    report = {
        "timestamp": timestamp,
        "multinomial_source": str(MULTINOMIAL.relative_to(OUTPUT_DIR)),
        "ordinal_source": str(ORDINAL.relative_to(OUTPUT_DIR)),
        "best_params": params,
        "performance": best,
    }
    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
