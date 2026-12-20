import json
import platform
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from credit_insight.data.cv_loader import load_fold
from credit_insight.models.logistic_regression import (
    EXTENDED_FEATURES,
    compute_fold_weights,
    evaluate_predictions,
)
from credit_insight.models.mlp import MLP


EXPERIMENT_NAME = "extended_grid_search"
USE_GRID_SEARCH = True
LEARNING_RATE_GRID = [0.0001, 0.0002, 0.0003, 0.0004, 0.00045]
DROPOUT_GRID = [0.2]
LAMBDA_GRID = [0.20, 0.25, 0.30, 0.35]
FOLDS = range(1, 6)
USE_BATCH_NORM = False
WEIGHT_DECAY = 0.0
USE_CLASS_WEIGHT = True
CLASS_WEIGHT_LAMBDA = 0.40
DROPOUT = 0.2
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.001
SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "MLP"


def make_dataset(X: pd.DataFrame, y: pd.Series, scaler: StandardScaler) -> TensorDataset:
    features = X.copy()
    features[EXTENDED_FEATURES] = scaler.transform(X[EXTENDED_FEATURES])
    return TensorDataset(
        torch.from_numpy(features.to_numpy(dtype=np.float32, copy=True)),
        torch.from_numpy(y.to_numpy(dtype=np.int64, copy=True)),
    )


@torch.no_grad()
def predict_logits(model: MLP, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.cat([model(features.to(device)).cpu() for features, _ in loader])


def train_model(
    model: MLP, dataset: TensorDataset, device: torch.device, fold: int,
    class_weights: dict[int, float] | None = None,
    learning_rate: float = LEARNING_RATE,
) -> tuple[pd.DataFrame, torch.Tensor]:
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    ordered_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )
    weights = None
    if class_weights is not None:
        weights = torch.tensor([class_weights[k] for k in range(3)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights).to(device)
    eval_criterion = nn.CrossEntropyLoss(weight=weights)
    targets = dataset.tensors[1]
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(features.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()

        logits = predict_logits(model, ordered_loader, device)
        train_loss = eval_criterion(logits, targets).item()
        macro_f1 = f1_score(targets.numpy(), logits.argmax(dim=1).numpy(), average="macro")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_macro_f1": macro_f1})
        if not USE_GRID_SEARCH:
            print(
                f"F{fold}/5 | Epoch {epoch}/{EPOCHS} | Loss {train_loss:.5f} | Macro F1 {macro_f1:.5f}",
                flush=True,
            )
    return pd.DataFrame(history), logits


def build_predictions(
    groups: pd.DataFrame, labels: pd.Series, logits: torch.Tensor
) -> pd.DataFrame:
    predictions = groups[["Source_Row", "Customer_ID"]].copy()
    predictions["y_true"] = labels.to_numpy()
    predictions["y_pred"] = logits.argmax(dim=1).numpy()
    predictions[["proba_0", "proba_1", "proba_2"]] = torch.softmax(logits, dim=1).numpy()
    return predictions


def save_results(
    folder: Path,
    model: MLP,
    scaler: StandardScaler,
    history: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    info: dict[str, object],
) -> None:
    folder.mkdir(exist_ok=False)
    torch.save(model.cpu().state_dict(), folder / "model.pt")
    joblib.dump(scaler, folder / "scaler.joblib")
    history.to_csv(folder / "training_history.csv", index=False)
    for split, frame in predictions.items():
        frame.to_csv(folder / f"{split}_predictions.csv", index=False)
    (folder / "training_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )


PreparedFold = tuple[dict[str, pd.DataFrame | pd.Series], StandardScaler, TensorDataset, TensorDataset]


def prepare_fold(fold: int) -> PreparedFold:
    data = load_fold(fold)
    scaler = StandardScaler().fit(data["X_train"][EXTENDED_FEATURES])
    train = make_dataset(data["X_train"], data["y_train"], scaler)
    val = make_dataset(data["X_val"], data["y_val"], scaler)
    return data, scaler, train, val


def train_fold(
    fold: int,
    run_dir: Path,
    device: torch.device,
    prepared: PreparedFold,
    learning_rate: float = LEARNING_RATE,
    dropout: float = DROPOUT,
    class_weight_lambda: float = CLASS_WEIGHT_LAMBDA,
) -> tuple[dict[str, pd.DataFrame], float]:
    data, scaler, train, val = prepared
    torch.manual_seed(SEED)
    model = MLP(dropout=dropout, use_batch_norm=USE_BATCH_NORM).to(device)
    class_weights = compute_fold_weights(data["y_train"], class_weight_lambda) if USE_CLASS_WEIGHT else None
    start = perf_counter()
    history, train_logits = train_model(model, train, device, fold, class_weights, learning_rate)
    elapsed = perf_counter() - start

    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False)
    val_logits = predict_logits(model, val_loader, device)
    predictions = {
        split: build_predictions(data[f"{split}_groups"], data[f"y_{split}"], logits)
        for split, logits in (("train", train_logits), ("val", val_logits))
    }
    if USE_GRID_SEARCH:
        return predictions, elapsed

    info = {
        "experiment_name": EXPERIMENT_NAME,
        "timestamp": run_dir.name,
        "fold_number": fold,
        "architecture": [str(layer) for layer in model],
        "epochs": EPOCHS,
        "dropout": dropout,
        "use_batch_norm": USE_BATCH_NORM,
        "batch_size": BATCH_SIZE,
        "learning_rate": learning_rate,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "class_weight": "partial" if USE_CLASS_WEIGHT else None,
        "use_class_weight": USE_CLASS_WEIGHT,
        "class_weight_lambda": class_weight_lambda if USE_CLASS_WEIGHT else None,
        "class_weights": class_weights,
        "seed": SEED,
        "device": str(device),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "training_seconds": elapsed,
        "feature_count": data["X_train"].shape[1],
        "feature_names": data["X_train"].columns.tolist(),
        "standardized_features": EXTENDED_FEATURES,
        "train_samples": len(train),
        "val_samples": len(val),
        "weight_decay": WEIGHT_DECAY,
    }
    save_results(run_dir / f"F{fold}", model, scaler, history, predictions, info)
    print(f"F{fold}/5 tamamlandı ({elapsed:.1f} sn)", flush=True)
    return predictions, elapsed


def evaluate_fold(predictions: dict[str, pd.DataFrame]) -> dict[str, float]:
    val = predictions["val"]
    actual, predicted = val["y_true"], val["y_pred"]
    return {
        **evaluate_predictions(predictions),
        "mae": mean_absolute_error(actual, predicted),
        "qwk": cohen_kappa_score(actual, predicted, labels=[0, 1, 2], weights="quadratic"),
        "good_to_poor_rate": (predicted[actual == 2] == 0).mean(),
        "two_step_error": (actual.sub(predicted).abs() == 2).mean(),
    }


def run_grid_search(run_dir: Path, device: torch.device) -> None:
    folds = {fold: prepare_fold(fold) for fold in FOLDS}
    keys = ["learning_rate", "dropout", "class_weight_lambda"]
    combinations = list(product(LEARNING_RATE_GRID, DROPOUT_GRID, LAMBDA_GRID))
    rows, summaries = [], []
    best_rank = None
    for index, values in enumerate(combinations, 1):
        params = dict(zip(keys, values))
        oof = []
        metrics = []
        for fold, prepared in folds.items():
            predictions, elapsed = train_fold(fold, run_dir, device, prepared, **params)
            scores = {**evaluate_fold(predictions), "training_seconds": elapsed}
            rows.append({**params, "fold": fold, **scores})
            metrics.append(scores)
            oof.append(predictions["val"].assign(fold=fold))

        frame = pd.DataFrame(metrics)
        mean = frame.mean().add_suffix("_mean").to_dict()
        std = frame.std(ddof=1).add_suffix("_std").to_dict()
        summaries.append({**params, **mean, **std})
        rank = (-mean["val_macro_f1_mean"], std["val_macro_f1_std"])
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_oof = pd.concat(oof, ignore_index=True)
            best_params = params
            performance = {**mean, **std}
        print(f"{index}/{len(combinations)} | {params} | Validation Macro F1 {-rank[0]:.5f}", flush=True)

    summary = pd.DataFrame(summaries).sort_values(
        ["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]
    )
    pd.DataFrame(rows).to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "grid_results.csv", index=False)
    best_oof.sort_values("Source_Row").to_csv(run_dir / "best_oof_predictions.csv", index=False)
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "timestamp": run_dir.name,
        "best_params": best_params,
        "performance": performance,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "device": str(device),
        "use_batch_norm": USE_BATCH_NORM,
        "weight_decay": WEIGHT_DECAY,
        "use_class_weight": USE_CLASS_WEIGHT,
    }
    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"En iyi kombinasyon: {best_params} | Validation Macro F1 {-best_rank[0]:.5f}")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / EXPERIMENT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    if USE_GRID_SEARCH:
        run_grid_search(run_dir, device)
        return
    for fold in FOLDS:
        train_fold(fold, run_dir, device, prepare_fold(fold))


if __name__ == "__main__":
    main()
