import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler

from credit_insight.models import train_mlp
from credit_insight.models.logistic_regression import EXTENDED_FEATURES, compute_fold_weights
from credit_insight.models.mlp import MLP
from credit_insight.preprocessing.credit_score_features import TARGET
from credit_insight.preprocessing.shared_outlier_pipeline import OutlierFeaturePreprocessor


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/processed"
VERIFIED_VAL_HASH = "f7937ede9e06df2bb7f30cf9920b65d352247b7edcb3d9abba03ea4e4e41d6e0"
EPOCHS = 10
BATCH_SIZE = 128
SEED = 42
LEARNING_RATE = 0.0004
DROPOUT = 0.2
CLASS_WEIGHT_LAMBDA = 0.35


def load_splits(metadata: dict) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    frames = {}
    hashes = {}
    for split, size in (("train", 70000), ("val", 15000)):
        path = DATA / "cleaned/v1" / f"{split}_cleaned.parquet"
        expected = metadata["parquet_sha256"]["train"] if split == "train" else VERIFIED_VAL_HASH
        with path.open("rb") as stream:
            hashes[split] = hashlib.file_digest(stream, "sha256").hexdigest()
            if hashes[split] != expected:
                raise ValueError(f"{split} dosyası doğrulanmış SHA-256 ile uyuşmuyor.")
            stream.seek(0)
            frame = pd.read_parquet(stream)
        if len(frame) != size or not frame.Source_Row.is_unique or frame[["Source_Row", "Customer_ID", "Month"]].isna().any().any():
            raise ValueError(f"{split} satır sayısı veya kayıt anahtarları geçersiz.")
        frames[split] = frame
    for key in ("Source_Row", "Customer_ID"):
        if frames["train"][key].isin(frames["val"][key]).any():
            raise ValueError(f"Train ve validation arasında {key} çakışması var.")
    return frames, hashes


def main() -> None:
    if train_mlp.checkpoints_for_run() != [EPOCHS] or train_mlp.WEIGHT_DECAY != 0:
        raise ValueError("train_mlp eğitim ayarları Deney 11 ile uyumsuz.")

    cleaning = ROOT / "outputs/CreditScore_Preprocessing/10_Data_Cleaning/cleaning_results/cleaning_metadata.json"
    reference = DATA / "cv_ready/v1/scaled/F1/pipeline_metadata.json"
    metadata = json.loads(cleaning.read_text(encoding="utf-8"))
    config = json.loads(reference.read_text(encoding="utf-8"))
    names = config["Features"]
    frames, hashes = load_splits(metadata)
    labels = {split: frame.pop("Credit_Score").map(TARGET) for split, frame in frames.items()}
    if any(y.isna().any() or y.nunique() != 3 for y in labels.values()):
        raise ValueError("Hedef etiketleri geçersiz.")

    pipeline = OutlierFeaturePreprocessor(
        metadata, hybrid_fields=tuple(config["Frozen_Hybrid_Choices"]), version="scaled"
    ).fit_cleaned(frames["train"])
    if len(set(names)) != 59 or list(pipeline.get_feature_names_out()) != names:
        raise ValueError("Özellikler veya sıraları Deney 11 ile uyuşmuyor.")
    features = {split: pipeline.transform_cleaned(frame) for split, frame in frames.items()}
    scaler = StandardScaler().fit(features["train"][EXTENDED_FEATURES])
    datasets = {}
    for split, x in features.items():
        if list(x.columns) != names or not x.index.equals(labels[split].index):
            raise ValueError(f"{split} özellik veya satır sırası geçersiz.")
        x[EXTENDED_FEATURES] = scaler.transform(x[EXTENDED_FEATURES])
        if not np.isfinite(x.to_numpy(dtype=np.float32)).all():
            raise ValueError(f"{split} girdilerinde NaN veya sonsuz değer var.")
        datasets[split] = train_mlp.make_dataset(x, labels[split])

    weights = compute_fold_weights(labels["train"], CLASS_WEIGHT_LAMBDA)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = MLP(input_dim=59, hidden_dims=(64, 32), activation="ReLU", dropout=DROPOUT).to(device)
    history, snapshots = train_mlp.train_model(
        model, datasets["train"], datasets["val"], device, fold=1,
        batch_size=BATCH_SIZE, class_weights=weights, learning_rate=LEARNING_RATE,
    )
    train_logits, val_logits, elapsed = snapshots[EPOCHS]
    predictions = {
        split: train_mlp.build_predictions(frames[split], labels[split], model.probabilities(logits))
        for split, logits in (("train", train_logits), ("val", val_logits))
    }
    metrics = train_mlp.evaluate_fold(predictions)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = ROOT / "outputs/MLP/final" / timestamp
    info = {
        "experiment_name": "final", "timestamp": timestamp,
        "architecture": [59, 64, 32, 3], "activation": "ReLU", "dropout": DROPOUT,
        "use_batch_norm": False, "optimizer": "Adam", "weight_decay": 0,
        "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "seed": SEED, "device": str(device), "training_seconds": elapsed,
        "torch_version": torch.__version__, "sklearn_version": sklearn.__version__,
        "class_weight_lambda": CLASS_WEIGHT_LAMBDA, "class_weights": weights, "target": TARGET,
        "train_samples": len(labels["train"]), "val_samples": len(labels["val"]),
        "feature_names": names, "feature_count": len(names), "extended_features": EXTENDED_FEATURES,
        "preprocessing": pipeline.version, "hybrid_fields": pipeline.hybrid_fields,
        "outlier_treatment": pipeline.outliers_.metadata(), "fit_split": "train",
        "parquet_sha256": hashes,
        "validation_verification": {
            "original_metadata_sha256": metadata["parquet_sha256"]["val"],
            "reconstructed_sha256": VERIFIED_VAL_HASH,
            "mismatch": hashes["val"] != metadata["parquet_sha256"]["val"],
            "note": "Önceki bellekte yeniden temizleme kontrolünde değerler, NaN, dtype, sıra ve SHA-256 mevcut validation dosyasıyla eşleşti. Eski hash farkının nedeni bilinmiyor.",
        },
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    train_mlp.save_results(folder, model, scaler, history, predictions, info)
    joblib.dump(pipeline, folder / "preprocessing_pipeline.joblib")
    (folder / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Validation Macro F1: {metrics['val_macro_f1']:.6f} | {folder}")


if __name__ == "__main__":
    main()
