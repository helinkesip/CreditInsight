import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import cohen_kappa_score, mean_absolute_error

from credit_insight.data.cv_loader import CV_DIR, validate_fold
from credit_insight.models import logistic_regression as lr
from credit_insight.preprocessing.credit_score_features import TARGET
from credit_insight.preprocessing.shared_outlier_pipeline import OutlierFeaturePreprocessor


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "data/processed/cleaned/v1"
CLEANING_METADATA = (
    ROOT / "outputs/CreditScore_Preprocessing/10_Data_Cleaning/cleaning_results/cleaning_metadata.json"
)
VERIFIED_VAL_HASH = "f7937ede9e06df2bb7f30cf9920b65d352247b7edcb3d9abba03ea4e4e41d6e0"
ALPHA = 2000.0
CLASS_WEIGHT_LAMBDA = 0.70


def prepare_data() -> tuple[lr.FoldData, OutlierFeaturePreprocessor, dict]:
    metadata = json.loads(CLEANING_METADATA.read_text(encoding="utf-8"))
    config = json.loads((CV_DIR / "F1/pipeline_metadata.json").read_text(encoding="utf-8"))
    hashes = {"train": metadata["parquet_sha256"]["train"], "val": VERIFIED_VAL_HASH}
    frames, targets, groups = {}, {}, {}
    for split, size in (("train", 70000), ("val", 15000)):
        with (CLEANED / f"{split}_cleaned.parquet").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[split]:
                raise ValueError(f"{split}: doğrulanmış dosya özetiyle uyuşmuyor.")
            stream.seek(0)
            frame = pd.read_parquet(stream)
        if len(frame) != size or not frame.Source_Row.is_unique:
            raise ValueError(f"{split}: {size} benzersiz kayıt bekleniyor.")
        groups[split] = frame[["Source_Row", "Customer_ID"]].copy()
        targets[split] = frame[["Source_Row"]].assign(Credit_Score=frame.pop("Credit_Score").map(TARGET))
        frames[split] = frame

    for key in ("Source_Row", "Customer_ID"):
        if groups["train"][key].isin(groups["val"][key]).any():
            raise ValueError(f"Train ve validation arasında {key} çakışması var.")

    pipeline = OutlierFeaturePreprocessor(
        metadata, hybrid_fields=tuple(config["Frozen_Hybrid_Choices"]), version="scaled"
    ).fit_cleaned(frames["train"])
    features = {split: pipeline.transform_cleaned(frame) for split, frame in frames.items()}
    validate_fold(
        features["train"], targets["train"], features["val"], targets["val"],
        groups["train"], groups["val"], config["Features"],
    )
    data = {}
    for split in frames:
        data[f"X_{split}"] = features[split]
        data[f"y_{split}"] = targets[split]["Credit_Score"]
        data[f"{split}_groups"] = groups[split]
    source = {
        "parquet_sha256": hashes,
        "original_val_sha256": metadata["parquet_sha256"]["val"],
        "validation_verification": "Kaynak veriden yeniden temizlenen validation dosyasının doğrulanmış SHA-256 değeri kullanıldı.",
        "fit_split": "train",
        "preprocessing": pipeline.version,
        "hybrid_fields": pipeline.hybrid_fields,
        "target": TARGET,
    }
    return lr.select_features(data), pipeline, source


def evaluate(predictions: dict[str, pd.DataFrame]) -> dict[str, float]:
    val = predictions["val"]
    actual, predicted = val["y_true"], val["y_pred"]
    return {
        **lr.evaluate_predictions(predictions),
        "mae": mean_absolute_error(actual, predicted),
        "qwk": cohen_kappa_score(actual, predicted, labels=[0, 1, 2], weights="quadratic"),
        "good_to_poor_rate": (predicted[actual == 2] == 0).mean(),
        "two_step_error": (actual.sub(predicted).abs() == 2).mean(),
    }


def main() -> None:
    if not (
        lr.FEATURE_MODE == "all" and lr.USE_EXTENDED_STANDARDIZATION
        and lr.USE_POLYNOMIAL_FEATURES and lr.POLYNOMIAL_MODE == "both"
    ):
        raise ValueError("LR dönüşüm ayarları Deney 14C ile uyumsuz.")

    data, pipeline, source = prepare_data()
    model, predictions, info = lr.train_fold(
        1, prepared=(data, pipeline.outliers_.metadata()), alpha=ALPHA, strength=CLASS_WEIGHT_LAMBDA
    )
    if info["feature_count"] != 249 or len(set(info["polynomial_feature_names"])) != 190:
        raise ValueError("59 temel ve 190 polynomial özellik bekleniyor.")
    metrics = evaluate(predictions)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = lr.OUTPUT_DIR / "final" / timestamp
    info.pop("fold_number")
    info.update(source, experiment_name="final", timestamp=timestamp, use_outlier_treatment=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    lr.save_results(folder, model, predictions, info)
    joblib.dump(pipeline, folder / "preprocessing_pipeline.joblib")
    (folder / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=lr.json_default, allow_nan=False), encoding="utf-8"
    )
    print(f"Validation Macro F1: {metrics['val_macro_f1']:.6f} | {folder}")


if __name__ == "__main__":
    main()
