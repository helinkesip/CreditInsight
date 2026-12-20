import json
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from credit_insight.data.cv_loader import load_fold
from credit_insight.models.logistic_regression import EXTENDED_FEATURES, compute_fold_weights
from credit_insight.models.mlp import MLP


EXPERIMENT_NAME = "batch_norm"
USE_BATCH_NORM = True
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
) -> tuple[pd.DataFrame, torch.Tensor]:
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    ordered_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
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


def train_fold(fold: int, run_dir: Path, device: torch.device) -> None:
    torch.manual_seed(SEED)
    data = load_fold(fold)
    scaler = StandardScaler().fit(data["X_train"][EXTENDED_FEATURES])
    train = make_dataset(data["X_train"], data["y_train"], scaler)
    model = MLP(dropout=DROPOUT, use_batch_norm=USE_BATCH_NORM).to(device)
    class_weights = (
        compute_fold_weights(data["y_train"], CLASS_WEIGHT_LAMBDA) if USE_CLASS_WEIGHT else None
    )
    start = perf_counter()
    history, train_logits = train_model(model, train, device, fold, class_weights)
    elapsed = perf_counter() - start

    val = make_dataset(data["X_val"], data["y_val"], scaler)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False)
    val_logits = predict_logits(model, val_loader, device)
    predictions = {
        split: build_predictions(data[f"{split}_groups"], data[f"y_{split}"], logits)
        for split, logits in (("train", train_logits), ("val", val_logits))
    }
    info = {
        "experiment_name": EXPERIMENT_NAME,
        "timestamp": run_dir.name,
        "fold_number": fold,
        "architecture": [str(layer) for layer in model],
        "epochs": EPOCHS,
        "dropout": DROPOUT,
        "use_batch_norm": USE_BATCH_NORM,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "weight_decay": 0.0,
        "class_weight": "partial" if USE_CLASS_WEIGHT else None,
        "use_class_weight": USE_CLASS_WEIGHT,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA if USE_CLASS_WEIGHT else None,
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


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / EXPERIMENT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    for fold in range(1, 6):
        train_fold(fold, run_dir, device)


if __name__ == "__main__":
    main()
