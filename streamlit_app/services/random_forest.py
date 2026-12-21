"""R05 tahmin servisi. Yalnızca doğrulanmış V07 nesnelerini kullanır."""

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
import streamlit as st

from .random_forest_input import MONTHS, PredictionInput

APP = Path(__file__).resolve().parents[1]
REFERENCE = APP.parent / "outputs/CreditScore_Models/Random_Forest/07_Final_Validation"
PORTABLE = APP / "artifacts/random_forest"
LOCAL = APP.parent / "data/processed/artifacts/v1/Random_Forest/07_Final_Validation"
FILES = ("model.joblib", "preprocessing_pipeline.joblib")
CLASSES = ("Poor", "Standard", "Good")


class ArtifactError(RuntimeError):
    """R05 dosyaları eksik veya çalışan ortamla uyumsuz."""


@dataclass(frozen=True)
class LocalExplanation:
    explained_class: str
    base_value: float
    contributions: tuple[tuple[str, float], ...]

    @property
    def top_five(self) -> tuple[tuple[str, float], ...]:
        return self.contributions[:5]

    @property
    def remainder(self) -> float:
        return sum(value for _, value in self.contributions[5:])


@dataclass(frozen=True)
class RandomForestPrediction:
    predicted_class: str
    probabilities: Mapping[str, float]
    confidence: float
    explanation: LocalExplanation | None = None


@dataclass(frozen=True)
class _Resources:
    model: object
    pipeline: object
    features: tuple[str, ...]


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ArtifactError(f"R05 dosyası bulunamadı veya okunamadı: {path.name}") from exc


def _validate_schema(model, pipeline, features: tuple[str, ...]) -> None:
    if (len(features) != 59 or len(set(features)) != 59
            or tuple(model.feature_names_in_) != features
            or tuple(pipeline.get_feature_names_out()) != features):
        raise ArtifactError("R05 için 59 özellik ve sıraları eşleşmelidir.")
    if list(model.classes_) != [0, 1, 2]:
        raise ArtifactError("R05 sınıf sırası eşleşmiyor.")
    if pipeline.metadata["months"] != dict(zip(MONTHS, range(1, 9))):
        raise ArtifactError("R05 ay eşlemesi değişmiş.")


@st.cache_resource(show_spinner=False)
def _load_verified(model_bytes: bytes, pipeline_bytes: bytes,
                   features: tuple[str, ...]) -> _Resources:
    try:
        model = joblib.load(BytesIO(model_bytes))
        pipeline = joblib.load(BytesIO(pipeline_bytes))
    except Exception as exc:
        raise ArtifactError("R05 yüklenemedi. credit_insight kurulumunu kontrol edin.") from exc
    _validate_schema(model, pipeline, features)
    return _Resources(model, pipeline, features)


def load_artifacts() -> _Resources:
    """Referans Git'teki V07 kaydıdır. İki dosya da doğrulanmadan açılmaz."""
    metadata = json.loads(_read(REFERENCE / "metadata.json"))
    features = tuple(pd.read_csv(BytesIO(_read(REFERENCE / "feature_names.csv")))["Feature"])
    versions = dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                    sklearn=sklearn.__version__, joblib=joblib.__version__, pyarrow=pyarrow.__version__)
    mismatches = [key for key, value in versions.items() if metadata["versions"].get(key) != value]
    if mismatches:
        raise ArtifactError("R05 sürüm uyuşmazlığı: " + ", ".join(mismatches))
    if (metadata["trial"] != "R05" or metadata["decision"] != "argmax"
            or tuple(metadata["probability_order"]) != CLASSES
            or metadata["target_mapping"] != dict(zip(CLASSES, range(3)))
            or tuple(metadata["feature_order"]) != features):
        raise ArtifactError("V07 özellik, sınıf veya karar bilgileri R05 ile uyumsuz.")
    directory = PORTABLE if any((PORTABLE / name).exists() for name in FILES) else LOCAL
    blobs = []
    for name in FILES:
        if not (directory / name).is_file():
            raise ArtifactError(
                f"{name} bulunamadı. İki R05 dosyasını streamlit_app/artifacts/random_forest/ "
                "klasörüne birlikte yerleştirin."
            )
        blob = _read(directory / name)
        if hashlib.sha256(blob).hexdigest() != metadata["artifact_sha256"][name]:
            raise ArtifactError(f"SHA-256 uyuşmazlığı: {name}. Güvenilir V07 dosyasını kullanın.")
        blobs.append(blob)
    return _load_verified(*blobs, features)


def raw_panel(request: PredictionInput) -> pd.DataFrame:
    """Aynı müşterinin geçmişi ve güncel kaydı için 24 ham sütun oluşturur."""
    if not isinstance(request, PredictionInput):
        raise TypeError("Random Forest için PredictionInput bekleniyor.")
    rows = []
    for index, (record, month) in enumerate(zip((*request.history, request.current),
                                                request.months, strict=True)):
        row = asdict(record)
        row.update(Source_Row=index, Customer_ID="request", Month=month)
        age = record.Credit_History_Age
        if age is not None:
            row["Credit_History_Age"] = f"{age // 12} Years and {age % 12} Months"
        loans = record.Type_of_Loan
        if loans:
            row["Type_of_Loan"] = loans[0] if len(loans) == 1 else ", ".join(loans[:-1]) + ", and " + loans[-1]
        else:
            row["Type_of_Loan"] = None
        rows.append(row)
    frame = pd.DataFrame(rows)
    # Boş sütunlarda da temizleyicinin beklediği metin ve sayı türlerini koru.
    text = {"Customer_ID", "Month", "Occupation", "Credit_History_Age", "Type_of_Loan",
            "Credit_Mix", "Payment_Behaviour", "Age", "Annual_Income", "Num_of_Loan",
            "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Outstanding_Debt",
            "Amount_invested_monthly", "Monthly_Balance"}
    for column in frame.columns:
        if column in text:
            frame[column] = frame[column].map(lambda x: np.nan if pd.isna(x) else str(x)).astype(object)
        elif column != "Source_Row":
            frame[column] = frame[column].astype(float)
    return frame


def _explain(model, row: pd.DataFrame, scores: np.ndarray, winner: int) -> LocalExplanation:
    """V09 ile aynı ölçekte, tek müşteri ve tek ay için katkıları hesaplar."""
    import shap

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                   model_output="raw")
    values = np.asarray(explainer.shap_values(row, check_additivity=True))
    base = np.asarray(explainer.expected_value)
    if (values.shape != (1, 59, 3) or base.shape != (3,)
            or not np.allclose(base + values[0].sum(axis=0), scores, atol=1e-6, rtol=0)):
        raise ArtifactError("SHAP katkıları model olasılıklarıyla doğrulanamadı.")
    items = zip(row.columns, values[0, :, winner].tolist(), strict=True)
    ranked = tuple(sorted(items, key=lambda pair: abs(pair[1]), reverse=True))
    return LocalExplanation(CLASSES[winner], float(base[winner]), ranked)


def predict(request: PredictionInput, *, explain: bool = False) -> RandomForestPrediction:
    """Geçmişi dönüşümde kullanır, yalnızca son ayı puanlar."""
    panel = raw_panel(request)
    resources = load_artifacts()
    allowed = resources.pipeline.metadata["loan_types"]
    for record in (*request.history, request.current):
        if any(loan not in allowed for loan in record.Type_of_Loan or ()):
            raise ValueError("R05 için tanımsız kredi türü.")
    features = resources.pipeline.transform(panel)
    if (tuple(features.columns) != resources.features or not features.index.equals(panel.index)
            or not np.isfinite(features.to_numpy()).all()):
        raise ArtifactError("R05 dönüşümünde özellik sırası, satırlar veya değerler geçersiz.")
    current = features.iloc[[-1]]
    probabilities = resources.model.predict_proba(current)
    if (probabilities.shape != (1, 3) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.isclose(probabilities.sum(), 1, atol=1e-12, rtol=0)):
        raise ArtifactError("R05 sınıf olasılıkları geçersiz.")
    scores = probabilities[0]
    winner = int(scores.argmax())
    explanation = _explain(resources.model, current, scores, winner) if explain else None
    return RandomForestPrediction(CLASSES[winner], MappingProxyType(dict(zip(CLASSES, scores.tolist()))),
                                  float(scores[winner]), explanation)
