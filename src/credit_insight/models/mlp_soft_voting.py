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


OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "MLP"
MULTICLASS = OUTPUT_DIR / "extended_grid_search" / "20261220_210404"
CORAL = OUTPUT_DIR / "coral_mlp" / "20261220_221453"
KEYS = ["Customer_ID", "y_true", "fold"]
LABELS = [0, 1, 2]
PROBAS = [f"proba_{label}" for label in LABELS]
WEIGHTS = ["w_multiclass", "w_coral"]


def load_oof(folder: Path) -> tuple[pd.DataFrame, dict]:
    metadata = json.loads((folder / "best_params.json").read_text(encoding="utf-8"))
    if metadata["experiment_name"] != folder.parent.name or metadata["timestamp"] != folder.name:
        raise ValueError(f"Deney bilgileri klasörle uyuşmuyor: {folder}")
    frame = pd.read_csv(
        folder / "best_oof_predictions.csv",
        usecols=["Source_Row", *KEYS, *PROBAS],
        dtype={"Source_Row": "int64", "Customer_ID": "string", "y_true": "int64", "fold": "int64"},
    ).set_index("Source_Row", verify_integrity=True).sort_index()
    if len(frame) != 70_000 or frame["Customer_ID"].fillna("").str.strip().eq("").any():
        raise ValueError(f"{folder}: 70.000 benzersiz satır ve geçerli müşteri kimlikleri gerekli.")
    if set(frame["fold"]) != set(range(1, 6)) or frame.groupby("Customer_ID")["fold"].nunique().max() > 1:
        raise ValueError(f"{folder}: Geçersiz fold veya birden fazla fold'da bulunan müşteri.")
    if any(set(group["y_true"]) != set(LABELS) for _, group in frame.groupby("fold")):
        raise ValueError(f"{folder}: Her fold 0, 1 ve 2 etiketlerini içermelidir.")
    probabilities = frame[PROBAS].to_numpy(dtype=float)
    totals = probabilities.sum(axis=1, keepdims=True)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(totals, 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{folder}: Geçersiz sınıf olasılıkları.")
    frame[PROBAS] = probabilities / totals
    return frame, metadata


def vote(multiclass: pd.DataFrame, coral: pd.DataFrame, w: float) -> pd.DataFrame:
    probabilities = w * multiclass[PROBAS].to_numpy() + (1 - w) * coral[PROBAS].to_numpy()
    result = multiclass[KEYS].copy()
    result["y_pred"] = probabilities.argmax(axis=1)
    result[PROBAS] = probabilities
    return result


def evaluate_fold(frame: pd.DataFrame) -> dict[str, float]:
    y, pred = frame["y_true"], frame["y_pred"]
    probabilities = frame[PROBAS].to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0
    )
    return {
        "val_macro_f1": f1.mean(),
        "accuracy": accuracy_score(y, pred),
        "weighted_f1": np.average(f1, weights=support),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "roc_auc_ovr_macro": roc_auc_score(
            y, probabilities, labels=LABELS, multi_class="ovr", average="macro"
        ),
        "log_loss": log_loss(y, probabilities, labels=LABELS),
        "mae": mean_absolute_error(y, pred),
        "qwk": cohen_kappa_score(y, pred, labels=LABELS, weights="quadratic"),
        "poor_recall": recall[0],
        "standard_recall": recall[1],
        "good_recall": recall[2],
        "poor_to_good_rate": (pred[y == 0] == 2).mean(),
        "good_to_poor_rate": (pred[y == 2] == 0).mean(),
        "two_step_error": (y.sub(pred).abs() == 2).mean(),
    }


def main() -> None:
    multiclass, multi_info = load_oof(MULTICLASS)
    coral, coral_info = load_oof(CORAL)
    if not multiclass[KEYS].equals(coral[KEYS]):
        raise ValueError("Source_Row, Customer_ID, y_true veya fold eşleşmiyor.")

    rows = []
    for step in range(11):
        w = step / 10
        predictions = vote(multiclass, coral, w)
        for fold, group in predictions.groupby("fold"):
            rows.append({
                "w_multiclass": w,
                "w_coral": (10 - step) / 10,
                "fold": fold,
                **evaluate_fold(group),
            })

    results = pd.DataFrame(rows)
    grouped = results.drop(columns="fold").groupby(WEIGHTS)
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary = summary.reset_index().sort_values(
        ["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]
    )
    hybrids = summary.query("0 < w_multiclass < 1")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / "hybrid_soft_voting" / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    results.to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "voting_results.csv", index=False)
    report = {
        "experiment_name": "hybrid_soft_voting",
        "timestamp": timestamp,
        "sources": {"multiclass": multi_info, "coral": coral_info},
    }
    for prefix, ranking in (("best", summary), ("best_hybrid", hybrids)):
        scores = ranking.iloc[0].to_dict()
        params = {key: scores.pop(key) for key in WEIGHTS}
        report[f"{prefix}_params"] = params
        report["performance" if prefix == "best" else "hybrid_performance"] = scores
        predictions = vote(multiclass, coral, params["w_multiclass"])
        predictions.to_csv(run_dir / f"{prefix}_oof_predictions.csv", index=True)
    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
