"""Nihai Polynomial Logistic Regression tahmin servisi.

Model: outputs/LogisticRegression/final/20261221_162436 (70k train ile eğitildi,
holdout macro F1 0.6417). Dosyalar scripts/export_streamlit_lr_mlp.py ile aktarılır
ve manifests/logistic_regression.json içindeki SHA-256 değerleriyle doğrulanır.
"""

from dataclasses import dataclass
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from . import lr_mlp_common as common
from .random_forest_input import PredictionInput

KEY = "logistic_regression"
TITLE = "Logistic Regression"


@dataclass(frozen=True)
class _Resources:
    pipeline: object
    model: object
    names: list[str]
    background: np.ndarray
    manifest: dict


def _versions() -> dict[str, str]:
    return dict(pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                joblib=joblib.__version__)


@st.cache_resource(show_spinner=False)
def load_artifacts() -> _Resources:
    manifest = common.read_manifest(KEY)
    common.check_environment(manifest, _versions())
    blobs = common.read_verified(KEY, manifest)
    try:
        pipeline = joblib.load(BytesIO(blobs["preprocessing_pipeline.joblib"]))
        model = joblib.load(BytesIO(blobs["model.joblib"]))
    except Exception as exc:
        raise common.ArtifactError("LR dosyaları açılamadı. credit_insight kurulumunu kontrol edin.") from exc
    names = manifest["feature_names"]
    if len(names) != common.N_FEATURES or list(model.classes_) != [0, 1, 2]:
        raise common.ArtifactError("LR özellik sayısı veya sınıf sırası beklenenden farklı.")
    return _Resources(pipeline, model, names, common.load_background(blobs["background.npy"]), manifest)


def _probability_function(resources: _Resources):
    model, names = resources.model, resources.names

    def proba(x: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(np.asarray(x, dtype=float), columns=names))

    return proba


def predict(request: PredictionInput, *, explain: bool = False) -> common.ModelPrediction:
    """Geçmişi dönüşümde kullanır, yalnızca son (güncel) ayı puanlar."""
    resources = load_artifacts()
    panel = common.cleaned_panel(request, resources.manifest["cleaned_schema"],
                                 resources.pipeline.metadata["loan_types"])
    features = common.model_features(resources.pipeline, panel, resources.names)
    row = features.iloc[[-1]].to_numpy(dtype=float)
    shap_inputs = (resources.background, resources.names, resources.manifest["shap"]) if explain else None
    return common.make_prediction(_probability_function(resources), row, explanation_inputs=shap_inputs)


def render_credit_card(data: dict) -> None:
    from .lr_mlp_view import render_card

    render_card(TITLE, predict, data)
