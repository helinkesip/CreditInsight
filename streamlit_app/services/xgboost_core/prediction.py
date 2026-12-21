"""V18 inference and the frozen V17-S02 decision rule."""
import numpy as np
import xgboost as xgb

from .preprocessing import sha256

LABELS = ("Poor", "Standard", "Good")
THRESHOLDS = {"Poor": 0.35, "Standard": 0.25, "Good": 0.45}
PROB_COLUMNS = [f"Probability_{label}" for label in LABELS]


def load_model(path, config, manifest):
    if sha256(path) != manifest["V18_Initial_Artifact_SHA256"]["Model"]:
        raise ValueError("Model dosyası kayıtlı V18 artifact'iyle uyuşmuyor.")
    model = xgb.XGBClassifier()
    model.load_model(path)
    booster = model.get_booster()
    if (booster.feature_names != config["Features"] or booster.num_boosted_rounds() != config["Params"]["n_estimators"]
            or not np.array_equal(model.classes_, np.arange(len(LABELS)))):
        raise ValueError("V18 modelinin özellik, sınıf veya tur şeması farklı.")
    return model


def threshold_classes(probabilities, thresholds=THRESHOLDS):
    p = np.asarray(probabilities, dtype=float)
    cuts = np.asarray([thresholds[label] for label in LABELS], dtype=float)
    if (p.ndim != 2 or p.shape[1] != len(LABELS) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-6)
            or not np.isfinite(cuts).all() or ((cuts < 0) | (cuts > 1)).any()):
        raise ValueError("Geçersiz V18 olasılıkları veya karar eşikleri.")
    eligible = p >= cuts
    preferred = np.where(eligible, p, -np.inf).argmax(axis=1)
    return np.where(eligible.any(axis=1), preferred, p.argmax(axis=1))


def predict(model, matrix, panel, thresholds):
    probabilities = model.predict_proba(matrix)
    selected = threshold_classes(probabilities, thresholds)
    result = panel[["Source_Row", "Customer_ID", "Month"]].reset_index(drop=True).copy()
    result[PROB_COLUMNS] = probabilities
    result["Predicted_Class"] = np.asarray(LABELS)[selected]
    return result, selected
