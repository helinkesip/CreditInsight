"""Portable V18 inference on a v1 cleaned customer panel with observed history."""
import hashlib
import importlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

LABELS = ("Poor", "Standard", "Good")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def threshold_classes(probabilities, thresholds):
    """Return one label index per row using V17-S02, preserving the original probabilities."""
    p = np.asarray(probabilities, dtype=float)
    cuts = np.asarray(thresholds, dtype=float)
    if (p.ndim != 2 or p.shape[1] != len(LABELS) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-6)
            or cuts.shape != (len(LABELS),) or not np.isfinite(cuts).all() or ((cuts < 0) | (cuts > 1)).any()):
        raise ValueError("Geçersiz sınıf olasılıkları veya karar eşikleri.")
    eligible = p >= cuts
    permitted = np.where(eligible, p, -np.inf).argmax(axis=1)
    return np.where(eligible.any(axis=1), permitted, p.argmax(axis=1))


def build_features(preprocessor, cleaned_panel, features):
    """Apply the V09/V16 FE01 source correction and strictly prior-month statistics."""
    from credit_insight.preprocessing.outlier_treatment import THRESHOLDS
    from credit_score_features import feature_frame
    from credit_score_imputation import reliable_frame
    from .temporal_credit_features import SOURCES, make_history

    panel = cleaned_panel.drop(columns=["Credit_Score", "ID", "Name", "SSN"], errors="ignore").reset_index(drop=True)
    meta = preprocessor.metadata
    if (panel.empty or panel[["Source_Row", "Customer_ID", "Month"]].isna().any().any()
            or not panel.Source_Row.is_unique or panel.duplicated(["Customer_ID", "Month"]).any()
            or not panel.Month.isin(meta["months"]).all()):
        raise ValueError("Panelde eksik veya tekrarlanan kaynak satırı, müşteri ya da ay bilgisi var.")
    imputed, _ = preprocessor.imputer_.transform(panel)
    corrected, _ = preprocessor.outliers_.transform(imputed, panel)
    engineered, _ = feature_frame(corrected, meta)
    current = preprocessor.transform_engineered(engineered)
    np.testing.assert_array_equal(current.index, panel.index)
    source, _ = reliable_frame(panel.set_index("Source_Row"), meta)
    source = source.reset_index()
    for name in set(SOURCES) & set(THRESHOLDS):
        original = panel[name]
        eligible = original.notna() & original.gt(THRESHOLDS[name]).fillna(False)
        replacement = corrected[name].astype(float)
        if not replacement.loc[eligible].between(0, THRESHOLDS[name]).all():
            raise ValueError(f"{name} uç değer düzeltmesi beklenen aralığın dışında.")
        source[name] = source[name].astype(float).mask(eligible, replacement)
        if not source.loc[original.isna(), name].isna().all():
            raise ValueError(f"{name} için impute edilmiş değer FE01 geçmişine girdi.")
    blocks, prior, _ = make_history(source, meta["months"], approved_current=())
    history = blocks["FE01"]
    np.testing.assert_array_equal(history.index, panel.Source_Row)
    if not (prior.Latest_Prior_Month.isna() | prior.Latest_Prior_Month.lt(prior.Month_Number)).all():
        raise ValueError("FE01 geçmişinde mevcut veya sonraki ay tespit edildi.")
    full = pd.concat([current.set_axis(pd.Index(panel.Source_Row)), history], axis=1)
    if not full.columns.is_unique or len(set(features)) != 39:
        raise ValueError("V18 özellik şeması geçersiz.")
    missing = set(features) - set(full)
    if missing:
        raise ValueError(f"Fit edilmiş preprocessing beklenen özellikleri üretmedi: {sorted(missing)}")
    matrix = full.loc[:, features]
    if np.isinf(matrix.to_numpy(dtype=float)).any():
        raise ValueError("V18 model girdisinde sonsuz değer var.")
    return matrix


class FinalModel:
    """In-memory inference object loaded from a trusted V18 bundle."""

    def __init__(self, preprocessor, model, metadata):
        self.preprocessor = preprocessor
        self.model = model
        self.metadata = metadata

    def predict(self, cleaned_panel):
        """Return aligned identifiers, T017 raw class probabilities, and the S02 prediction."""
        required = self.metadata["Required_Clean_Input"]
        missing = set(required) - set(cleaned_panel.columns)
        if missing:
            raise ValueError(f"v1 temiz panelinde eksik sütunlar: {sorted(missing)}")
        metadata = self.metadata
        x = build_features(self.preprocessor, cleaned_panel[required], metadata["Features"])
        p = self.model.predict_proba(x)
        cuts = [metadata["Thresholds"][label] for label in LABELS]
        selected = threshold_classes(p, cuts)
        result = cleaned_panel[["Source_Row", "Customer_ID", "Month"]].reset_index(drop=True).copy()
        for i, label in enumerate(LABELS):
            result[f"Probability_{label}"] = p[:, i]
        result["Predicted_Class"] = np.asarray(LABELS)[selected]
        return result


def load_bundle(path):
    """Load a trusted V18 export. Add its runtime directory to sys.path before importing this module."""
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("Format") != "CreditInsight-V18-v1":
        raise ValueError("V18 paket biçimi uyuşmuyor.")
    for name in ("final_model.json", "preprocessing_pipeline.joblib", "inference_config.json"):
        if _sha256(root / name) != manifest["Files"][name]:
            raise ValueError(f"Paket dosya özeti farklı: {name}")
    modules = {
        "credit_score_features": "credit_score_features.py",
        "credit_score_imputation": "credit_score_imputation.py",
        "temporal_credit_features": "temporal_credit_features.py",
        "credit_insight.preprocessing.shared_outlier_pipeline": "credit_insight/preprocessing/shared_outlier_pipeline.py",
        "credit_insight.preprocessing.outlier_treatment": "credit_insight/preprocessing/outlier_treatment.py",
    }
    for name, file in modules.items():
        expected = manifest["Files"][f"runtime/{file}"]
        if _sha256(root / "runtime" / file) != expected:
            raise ValueError(f"Paket runtime dosyası farklı: {file}")
        module = importlib.import_module(name)
        if _sha256(module.__file__) != expected:
            raise ValueError(f"Python oturumunda farklı bir modül sürümü yüklü: {name}")
    config = json.loads((root / "inference_config.json").read_text(encoding="utf-8"))
    if config["Class_Order"] != list(LABELS) or len(set(config["Features"])) != 39:
        raise ValueError("V18 sınıf veya özellik sırası farklı.")
    preprocessor = joblib.load(root / "preprocessing_pipeline.joblib")
    model = xgb.XGBClassifier()
    model.load_model(root / "final_model.json")
    if (model.get_booster().feature_names != config["Features"]
            or model.get_booster().num_boosted_rounds() != config["Params"]["n_estimators"]
            or not np.array_equal(model.classes_, np.arange(len(LABELS)))):
        raise ValueError("Modelin özellik, sınıf ya da tur yapılandırması paketle uyuşmuyor.")
    return FinalModel(preprocessor, model, config)
