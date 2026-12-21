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
from sklearn.compose import ColumnTransformer
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from credit_insight.data.cv_loader import load_fold
from credit_insight.models.logistic_regression import (
    EXTENDED_FEATURES,
    RATIO_FEATURES,
    compute_fold_weights,
    create_model as create_lr_model,
    evaluate_predictions,
)
from credit_insight.models.mlp import ACTIVATIONS, MLP
from credit_insight.models.mlp_soft_voting import MULTICLASS, PROBAS, evaluate_fold as evaluate_oof


EXPERIMENT_NAME = "seed_stability"
USE_SEED_STABILITY = True
SEEDS = [42, 123, 2024, 3407, 999]
USE_ACTIVATION_ANALYSIS = False
USE_DEPTH_ANALYSIS = False
ARCHITECTURE_ANALYSIS = USE_DEPTH_ANALYSIS or USE_ACTIVATION_ANALYSIS
BASELINE_DIMS = (64, 32)
DEPTH_GRID = [(64,), BASELINE_DIMS, (64, 32, 16)]
POLYNOMIAL_MODE = None
USE_THRESHOLD_OPTIMIZATION = False
USE_MULTITASK = False
BETA_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
INITIAL_THRESHOLDS = (-1.0, 1.0)
USE_GRID_SEARCH = False
USE_ORDINAL = False
USE_CORAL = False
USE_EPOCH_ANALYSIS = False
ANALYSIS_EPOCHS = [10, 15, 20, 25, 30]
EPOCH_GRID = [5, 10, 15, 20]
BATCH_SIZE_GRID = [64, 128, 256]
FOLDS = range(1, 6)
USE_BATCH_NORM = False
WEIGHT_DECAY = 0.0
USE_CLASS_WEIGHT = True
CLASS_WEIGHT_LAMBDA = 0.35
DROPOUT = 0.2
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.0004
SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "MLP"


class CoralLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        targets = torch.stack((labels > 0, labels > 1), dim=1).to(logits.dtype)
        losses = self.bce(logits, targets).sum(dim=1)
        if self.weight is None:
            return losses.mean()
        weights = self.weight[labels]
        return (weights * losses).sum() / weights.sum()


def checkpoints_for_run() -> list[int]:
    if USE_MULTITASK:
        return [EPOCHS]
    if USE_GRID_SEARCH:
        return EPOCH_GRID
    if USE_EPOCH_ANALYSIS and USE_ORDINAL:
        return ANALYSIS_EPOCHS
    return [EPOCHS]


def polynomial_transformer() -> Pipeline:
    sources = [
        "Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt",
        "Credit_Utilization_Ratio", "Total_EMI_per_month", "Amount_invested_monthly",
        *RATIO_FEATURES, *EXTENDED_FEATURES,
    ]
    scaler = create_lr_model(None, 1.0, EXTENDED_FEATURES).named_steps["transformer"]
    terms = make_pipeline(PolynomialFeatures(degree=(2, 2), include_bias=False), StandardScaler())
    expanded = ColumnTransformer(
        [("original", "passthrough", slice(None)), ("both", terms, sources)],
        verbose_feature_names_out=False,
    )
    return make_pipeline(scaler, expanded).set_output(transform="pandas")


def make_dataset(features: pd.DataFrame, y: pd.Series) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(features.to_numpy(dtype=np.float32, copy=True)),
        torch.from_numpy(y.to_numpy(dtype=np.int64, copy=True)),
    )


@torch.no_grad()
def predict_logits(model: MLP, loader: DataLoader, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.cat([model(features.to(device)).cpu() for features, _ in loader])


def train_model(
    model: MLP, dataset: TensorDataset, val: TensorDataset, device: torch.device, fold: int,
    batch_size: int,
    class_weights: dict[int, float] | None = None,
    learning_rate: float = LEARNING_RATE,
    beta: float | None = None,
) -> tuple[pd.DataFrame, dict[int, tuple[torch.Tensor, torch.Tensor, float]]]:
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    ordered_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(
        val, batch_size=batch_size, shuffle=False, generator=torch.Generator().manual_seed(SEED)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )
    weights = None
    if class_weights is not None:
        weights = torch.tensor([class_weights[k] for k in range(3)], dtype=torch.float32)
    loss_type = nn.NLLLoss if model.use_ordinal else nn.CrossEntropyLoss
    if model.use_coral:
        loss_type = CoralLoss
    criterion = loss_type(weight=weights).to(device)
    eval_criterion = loss_type(weight=weights)
    if beta is not None:
        auxiliary = CoralLoss(weight=weights).to(device)
        eval_auxiliary = CoralLoss(weight=weights)
    targets = dataset.tensors[1]
    history = []
    checkpoints = checkpoints_for_run()
    snapshots = {}
    elapsed = 0.0
    for epoch in range(1, max(checkpoints) + 1):
        start = perf_counter()
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            labels = labels.to(device)
            outputs = model(features.to(device))
            if beta is None:
                loss = criterion(outputs, labels)
            else:
                loss = criterion(outputs[:, :3].contiguous(), labels)
                if beta:
                    loss = loss + beta * auxiliary(outputs[:, 3:], labels)
            loss.backward()
            optimizer.step()

        logits = predict_logits(model, ordered_loader, device)
        components = {}
        if beta is None:
            train_loss = eval_criterion(logits, targets).item()
        else:
            multiclass_loss = eval_criterion(logits[:, :3], targets).item()
            coral_loss = eval_auxiliary(logits[:, 3:], targets).item()
            train_loss = multiclass_loss + beta * coral_loss
            components = {
                "multiclass_loss": multiclass_loss,
                "coral_loss": coral_loss,
                "total_loss": train_loss,
            }
        predicted = model.probabilities(logits).argmax(dim=1)
        macro_f1 = f1_score(targets.numpy(), predicted.numpy(), average="macro")
        record = {"epoch": epoch, "train_loss": train_loss, "train_macro_f1": macro_f1, **components}
        if USE_EPOCH_ANALYSIS and model.use_ordinal and not USE_GRID_SEARCH:
            gap = model.gap.detach()
            record.update(
                theta1=model.theta1.item(),
                theta2=(model.theta1.detach() + gap).item(),
                threshold_gap=gap.item(),
            )
            counts = torch.bincount(predicted, minlength=3).tolist()
            for label, count in zip(("poor", "standard", "good"), counts):
                record[f"train_pred_{label}_count"] = count
                record[f"train_pred_{label}_rate"] = count / len(targets)
        history.append(record)
        elapsed += perf_counter() - start
        if epoch in checkpoints:
            snapshots[epoch] = logits, predict_logits(model, val_loader, device), elapsed
        if not (USE_GRID_SEARCH or ARCHITECTURE_ANALYSIS or USE_SEED_STABILITY) and beta is None:
            print(
                f"F{fold}/5 | Epoch {epoch}/{max(checkpoints)} | Loss {train_loss:.5f} | Macro F1 {macro_f1:.5f}",
                flush=True,
            )
    return pd.DataFrame(history), snapshots


def build_predictions(
    groups: pd.DataFrame, labels: pd.Series, probabilities: torch.Tensor
) -> pd.DataFrame:
    predictions = groups[["Source_Row", "Customer_ID"]].copy()
    predictions["y_true"] = labels.to_numpy()
    predictions["y_pred"] = probabilities.argmax(dim=1).numpy()
    predictions[["proba_0", "proba_1", "proba_2"]] = probabilities.numpy()
    return predictions


def save_results(
    folder: Path,
    model: MLP,
    scaler: StandardScaler | Pipeline,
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


PreparedFold = tuple[dict[str, pd.DataFrame | pd.Series], StandardScaler | Pipeline, TensorDataset, TensorDataset]


def prepare_fold(fold: int) -> PreparedFold:
    data = load_fold(fold)
    if POLYNOMIAL_MODE == "both":
        scaler = polynomial_transformer()
        data["X_train"] = scaler.fit_transform(data["X_train"])
        data["X_val"] = scaler.transform(data["X_val"])
        columns = data["X_train"].columns
        if len(columns) != 249 or not columns.is_unique or not columns.equals(data["X_val"].columns):
            raise ValueError(f"F{fold}: 249 benzersiz ve sıralı özellik bekleniyor.")
    else:
        scaler = StandardScaler().fit(data["X_train"][EXTENDED_FEATURES])
        for key in ("X_train", "X_val"):
            data[key][EXTENDED_FEATURES] = scaler.transform(data[key][EXTENDED_FEATURES])
    train = make_dataset(data["X_train"], data["y_train"])
    val = make_dataset(data["X_val"], data["y_val"])
    return data, scaler, train, val


def train_fold(
    fold: int,
    run_dir: Path,
    device: torch.device,
    prepared: PreparedFold,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    dropout: float = DROPOUT,
    class_weight_lambda: float = CLASS_WEIGHT_LAMBDA,
    beta: float | None = None,
    hidden_dims: tuple[int, ...] = BASELINE_DIMS,
    activation: str = "ReLU",
    seed: int = SEED,
) -> dict[int, tuple[dict[str, pd.DataFrame], float, int]]:
    data, scaler, train, val = prepared
    torch.manual_seed(seed)
    model = MLP(
        input_dim=data["X_train"].shape[1],
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
        use_batch_norm=USE_BATCH_NORM,
        use_ordinal=USE_ORDINAL and beta is None,
        use_coral=USE_ORDINAL and USE_CORAL and beta is None,
        use_multitask=beta is not None,
        initial_thresholds=INITIAL_THRESHOLDS,
    ).to(device)
    class_weights = compute_fold_weights(data["y_train"], class_weight_lambda) if USE_CLASS_WEIGHT else None
    history, snapshots = train_model(
        model, train, val, device, fold, batch_size, class_weights, learning_rate, beta
    )
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results = {}
    for epoch, (train_logits, val_logits, elapsed) in snapshots.items():
        predictions = {
            split: build_predictions(
                data[f"{split}_groups"], data[f"y_{split}"], model.probabilities(logits)
            )
            for split, logits in (("train", train_logits), ("val", val_logits))
        }
        results[epoch] = predictions, elapsed, parameter_count
    if beta is not None:
        folder = run_dir / f"F{fold}" / f"beta_{beta:g}"
        folder.mkdir(parents=True, exist_ok=False)
        history.assign(fold=fold, beta=beta).to_csv(folder / "training_history.csv", index=False)
        return results
    if USE_GRID_SEARCH or ARCHITECTURE_ANALYSIS or USE_SEED_STABILITY:
        return results
    if USE_EPOCH_ANALYSIS and model.use_ordinal:
        folder = run_dir / f"F{fold}"
        folder.mkdir(exist_ok=False)
        history.to_csv(folder / "training_history.csv", index=False)
        return results

    predictions, elapsed, _ = results[EPOCHS]
    info = {
        "experiment_name": EXPERIMENT_NAME,
        "timestamp": run_dir.name,
        "fold_number": fold,
        "architecture": [str(layer) for layer in model],
        "epochs": EPOCHS,
        "dropout": dropout,
        "use_batch_norm": USE_BATCH_NORM,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": "Adam",
        "model_type": "Cumulative Link MLP (Proportional Odds)" if model.use_ordinal else "Multiclass MLP",
        "use_ordinal": model.use_ordinal,
        "use_coral": model.use_coral,
        "loss": "NLLLoss" if model.use_ordinal else "CrossEntropyLoss",
        "class_weight": "partial" if USE_CLASS_WEIGHT else None,
        "use_class_weight": USE_CLASS_WEIGHT,
        "class_weight_lambda": class_weight_lambda if USE_CLASS_WEIGHT else None,
        "class_weights": class_weights,
        "seed": seed,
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
    if isinstance(scaler, Pipeline):
        info.update(
            polynomial_mode=POLYNOMIAL_MODE,
            input_feature_names=scaler.feature_names_in_.tolist(),
            polynomial_feature_names=data["X_train"].columns[scaler.n_features_in_:].tolist(),
        )
    if model.use_ordinal:
        info["thresholds"] = [model.theta1.item(), (model.theta1 + model.gap).item()]
    if model.use_coral:
        info.update(model_type="CORAL MLP", loss="CoralLoss")
    save_results(run_dir / f"F{fold}", model, scaler, history, predictions, info)
    print(f"F{fold}/5 tamamlandı ({elapsed:.1f} sn)", flush=True)
    return results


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


def summarize_results(fold_results: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = fold_results.drop(columns="fold").groupby(keys)
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    return summary.reset_index().sort_values(
        ["val_macro_f1_mean", "val_macro_f1_std"], ascending=[False, True]
    )


def optimize_thresholds() -> None:
    source = json.loads((MULTICLASS / "best_params.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(
        MULTICLASS / "best_oof_predictions.csv",
        dtype={"Source_Row": "int64", "fold": "int64", **dict.fromkeys(PROBAS, "float32")},
    )
    if len(oof) != 70_000 or not oof["Source_Row"].is_unique or oof.isna().any().any():
        raise ValueError("70.000 benzersiz ve eksiksiz OOF kaydı gerekli.")
    if set(oof["fold"]) != set(FOLDS) or oof.groupby("Customer_ID")["fold"].nunique().max() > 1:
        raise ValueError("Fold kimlikleri veya müşteri ayrımı geçersiz.")
    if any(set(group["y_true"]) != {0, 1, 2} for _, group in oof.groupby("fold")):
        raise ValueError("Her fold üç hedef sınıfını içermelidir.")
    probabilities = oof[PROBAS].to_numpy()
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Geçersiz OOF olasılıkları.")
    if not np.array_equal(probabilities.argmax(axis=1), oof["y_pred"]):
        raise ValueError("(1, 1) tahminleri Deney 11 ile uyuşmuyor.")

    grid = [i / 100 for i in range(70, 131, 5)]
    keys = ["w_poor", "w_good"]
    rows = []
    for poor, good in product(grid, repeat=2):
        oof["y_pred"] = (probabilities * [poor, 1.0, good]).argmax(axis=1)
        for fold, group in oof.groupby("fold"):
            rows.append({"w_poor": poor, "w_good": good, "fold": fold, **evaluate_oof(group)})

    results = pd.DataFrame(rows)
    summary = summarize_results(results, keys)
    baseline = summary.loc[summary[keys].eq(1).all(axis=1), "val_macro_f1_mean"].item()
    if not np.isclose(baseline, source["performance"]["val_macro_f1_mean"], rtol=0, atol=1e-10):
        raise ValueError("(1, 1) Macro F1 değeri Deney 11 ile uyuşmuyor.")
    performance = summary.iloc[0].to_dict()
    params = {key: performance.pop(key) for key in keys}
    oof["y_pred"] = (probabilities * [params["w_poor"], 1.0, params["w_good"]]).argmax(axis=1)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / "threshold_optimization" / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    results.to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "grid_results.csv", index=False)
    oof.to_csv(run_dir / "best_oof_predictions.csv", index=False)
    report = {
        "experiment_name": "threshold_optimization",
        "timestamp": timestamp,
        "source": str(MULTICLASS.relative_to(OUTPUT_DIR)),
        "exploratory": True,
        "note": "Ağırlık seçimi ve değerlendirme aynı OOF tahminleri üzerinde yapılmıştır.",
        "baseline_val_macro_f1_mean": baseline,
        "best_params": {**params, "w_standard": 1.0},
        "performance": performance,
    }
    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def compare_baseline(predictions: pd.DataFrame) -> dict[str, object]:
    source = json.loads((MULTICLASS / "best_params.json").read_text(encoding="utf-8"))
    reference = pd.read_csv(MULTICLASS / "best_oof_predictions.csv", index_col="Source_Row")
    current = predictions.set_index("Source_Row", verify_integrity=True).sort_index()
    reference = reference.sort_index()
    keys = ["Customer_ID", "fold", "y_true"]
    if not current.index.equals(reference.index) or not np.array_equal(
        current[keys].to_numpy(), reference[keys].to_numpy()
    ):
        raise ValueError("Deney 11 OOF kayıtları veya fold ayrımları eşleşmiyor.")
    expected = source["performance"]["val_macro_f1_mean"]
    actual = np.mean([
        f1_score(group["y_true"], group["y_pred"], average="macro")
        for _, group in current.groupby("fold")
    ])
    differences = int((current["y_pred"] != reference["y_pred"]).sum())
    return {
        "source": str(MULTICLASS.relative_to(OUTPUT_DIR)),
        "reference_macro_f1": expected,
        "current_macro_f1": float(actual),
        "prediction_differences": differences,
        "reproduced": differences == 0 and abs(float(actual) - expected) < 1e-10,
    }


def save_seed_stability(
    run_dir: Path, results: pd.DataFrame, oof: dict[tuple, list[pd.DataFrame]], device: torch.device
) -> None:
    metrics = results.drop(columns=["epochs", "batch_size", "fold"]).groupby("seed", sort=False)
    stats = ["mean", "std", "min", "max"]
    per_seed = metrics.agg(stats)
    per_seed.columns = ["_".join(column) for column in per_seed.columns]
    results.to_csv(run_dir / "fold_results.csv", index=False)
    per_seed.to_csv(run_dir / "seed_results.csv")
    metrics.mean().agg(stats).T.to_csv(run_dir / "stability_summary.csv", index_label="metric")

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "seeds": SEEDS,
        "hidden_dims": BASELINE_DIMS,
        "activation": "ReLU",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA,
        "device": str(device),
    }
    for (_, _, seed), parts in oof.items():
        predictions = pd.concat(parts, ignore_index=True).sort_values("Source_Row")
        predictions.to_csv(run_dir / f"oof_predictions_seed_{seed}.csv", index=False)
        if seed == 42:
            report["baseline_check"] = compare_baseline(predictions)
            print(f"Deney 11 karşılaştırması: {report['baseline_check']}")
    (run_dir / "run_metadata.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_grid_search(run_dir: Path, device: torch.device) -> None:
    batch_sizes = BATCH_SIZE_GRID if USE_GRID_SEARCH and not USE_MULTITASK else [BATCH_SIZE]
    keys = ["epochs", "batch_size"]
    if USE_SEED_STABILITY:
        settings = [{"seed": seed} for seed in SEEDS]
    elif ARCHITECTURE_ANALYSIS:
        if USE_ACTIVATION_ANALYSIS:
            parameter, values, baseline = "activation", list(ACTIVATIONS), "ReLU"
        else:
            parameter, values, baseline = "hidden_dims", DEPTH_GRID, BASELINE_DIMS
        settings = [{parameter: value} for value in values]
        keys.extend([parameter, "trainable_parameters"])
    elif USE_MULTITASK:
        settings = [{"beta": beta} for beta in BETA_GRID]
        keys.append("beta")
    else:
        settings = [{"batch_size": size} for size in batch_sizes]
    rows = []
    oof = {}
    for fold in FOLDS:
        prepared = prepare_fold(fold)
        for setting in settings:
            results = train_fold(fold, run_dir, device, prepared, **setting)
            for epoch, (predictions, elapsed, count) in results.items():
                params = {"epochs": epoch, "batch_size": BATCH_SIZE, **setting}
                if ARCHITECTURE_ANALYSIS:
                    params["trainable_parameters"] = count
                    if setting[parameter] == baseline:
                        baseline_key = tuple(params.values())
                rows.append({
                    **params,
                    "fold": fold,
                    **evaluate_fold(predictions),
                    "training_seconds": elapsed,
                })
                oof.setdefault(tuple(params.values()), []).append(predictions["val"].assign(fold=fold))
            print(f"F{fold}/5 | {params} | {len(rows)} değerlendirme", flush=True)

    fold_results = pd.DataFrame(rows)
    if USE_SEED_STABILITY:
        save_seed_stability(run_dir, fold_results, oof, device)
        return
    summary = summarize_results(fold_results, keys)
    performance = summary.head(1).to_dict(orient="records")[0]
    best_params = {key: performance.pop(key) for key in keys}
    best_oof = pd.concat(oof[tuple(best_params.values())], ignore_index=True)
    fold_results.to_csv(run_dir / "fold_results.csv", index=False)
    summary.to_csv(run_dir / "grid_results.csv", index=False)
    best_oof.sort_values("Source_Row").to_csv(run_dir / "best_oof_predictions.csv", index=False)
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "timestamp": run_dir.name,
        "best_params": best_params,
        "performance": performance,
        "epoch_grid": checkpoints_for_run(),
        "batch_size_grid": batch_sizes,
        "use_ordinal": USE_ORDINAL,
        "use_coral": USE_ORDINAL and USE_CORAL,
        "initial_thresholds": INITIAL_THRESHOLDS if USE_ORDINAL else None,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA,
        "seed": SEED,
        "device": str(device),
        "use_batch_norm": USE_BATCH_NORM,
        "weight_decay": WEIGHT_DECAY,
        "use_class_weight": USE_CLASS_WEIGHT,
    }
    if ARCHITECTURE_ANALYSIS:
        if USE_ACTIVATION_ANALYSIS:
            report.update(activation_grid=values, hidden_dims=BASELINE_DIMS)
        else:
            report["depth_grid"] = DEPTH_GRID
        report["baseline_check"] = compare_baseline(pd.concat(oof[baseline_key]))
        print(f"Deney 11 karşılaştırması: {report['baseline_check']}")
    if USE_MULTITASK:
        report.update(
            model_type="Multi-Task MLP",
            beta_grid=BETA_GRID,
            prediction_head="multiclass",
            initial_thresholds=INITIAL_THRESHOLDS,
            use_coral=True,
        )
    (run_dir / "best_params.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"En iyi kombinasyon: {best_params} | Validation Macro F1 {performance['val_macro_f1_mean']:.5f}")


def main() -> None:
    if USE_THRESHOLD_OPTIMIZATION:
        optimize_thresholds()
        return
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / EXPERIMENT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    if USE_SEED_STABILITY or ARCHITECTURE_ANALYSIS or USE_MULTITASK or USE_GRID_SEARCH or (USE_EPOCH_ANALYSIS and USE_ORDINAL):
        run_grid_search(run_dir, device)
        return
    rows, oof = [], []
    for fold in FOLDS:
        results = train_fold(fold, run_dir, device, prepare_fold(fold))
        if POLYNOMIAL_MODE == "both":
            predictions, elapsed, _ = results[EPOCHS]
            rows.append({"fold": fold, **evaluate_fold(predictions), "training_seconds": elapsed})
            oof.append(predictions["val"].assign(fold=fold))
    if oof:
        pd.DataFrame(rows).to_csv(run_dir / "fold_results.csv", index=False)
        pd.concat(oof).sort_values("Source_Row").to_csv(run_dir / "oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
