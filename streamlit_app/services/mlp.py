"""Nihai MLP tahmin servisi.

Model: outputs/MLP/final/20261221_161230 (59→64→32→3, ReLU, dropout 0.2; 70k train ile
eğitildi, holdout macro F1 0.6523). Dosyalar scripts/export_streamlit_lr_mlp.py ile aktarılır
ve manifests/mlp.json içindeki SHA-256 değerleriyle doğrulanır. Tahmin CPU üzerinde,
eval modunda (dropout kapalı) yapılır.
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

KEY = "mlp"
TITLE = "MLP"


@dataclass(frozen=True)
class _Resources:
    pipeline: object
    model: object
    scaler: object
    names: list[str]
    extended: list[str]
    background: np.ndarray
    manifest: dict


def _versions() -> dict[str, str]:
    import torch

    return dict(pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                joblib=joblib.__version__, torch=torch.__version__.split("+")[0])


@st.cache_resource(show_spinner=False)
def load_artifacts() -> _Resources:
    import torch
    from credit_insight.models.mlp import MLP

    manifest = common.read_manifest(KEY)
    common.check_environment(manifest, _versions())
    blobs = common.read_verified(KEY, manifest)
    try:
        pipeline = joblib.load(BytesIO(blobs["preprocessing_pipeline.joblib"]))
        scaler = joblib.load(BytesIO(blobs["scaler.joblib"]))
        model = MLP(input_dim=common.N_FEATURES, hidden_dims=tuple(manifest["architecture"][1:-1]),
                    activation=manifest["activation"], dropout=manifest["dropout"],
                    use_batch_norm=manifest["use_batch_norm"])
        state = torch.load(BytesIO(blobs["model.pt"]), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        raise common.ArtifactError("MLP dosyaları açılamadı. torch ve credit_insight kurulumunu kontrol edin.") from exc
    model.eval()
    names = manifest["feature_names"]
    if len(names) != common.N_FEATURES or list(scaler.feature_names_in_) != manifest["extended_features"]:
        raise common.ArtifactError("MLP özellik veya ölçekleme listesi beklenenden farklı.")
    return _Resources(pipeline, model, scaler, names, manifest["extended_features"],
                      common.load_background(blobs["background.npy"]), manifest)


def _probability_function(resources: _Resources):
    import torch

    model = resources.model

    def proba(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(x, dtype=np.float32))
            return model.probabilities(model(tensor)).numpy().astype(np.float64)

    return proba


def predict(request: PredictionInput, *, explain: bool = False) -> common.ModelPrediction:
    """Geçmişi dönüşümde kullanır, yalnızca son (güncel) ayı puanlar."""
    resources = load_artifacts()
    panel = common.cleaned_panel(request, resources.manifest["cleaned_schema"],
                                 resources.pipeline.metadata["loan_types"])
    features = common.model_features(resources.pipeline, panel, resources.names)
    features[resources.extended] = resources.scaler.transform(features[resources.extended])
    row = features.iloc[[-1]].to_numpy(dtype=np.float32)
    shap_inputs = (resources.background, resources.names, resources.manifest["shap"]) if explain else None
    return common.make_prediction(_probability_function(resources), row, explanation_inputs=shap_inputs)


def render_credit_card(data: dict) -> None:
    from .lr_mlp_view import render_card

    render_card(TITLE, predict, data)
