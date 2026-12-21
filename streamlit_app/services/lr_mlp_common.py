"""Logistic Regression ve MLP servislerinin ortak parçaları.

İki model aynı ortak preprocessing pipeline'ını (OutlierFeaturePreprocessor) kullanır.
Pipeline temizlenmiş veri formatı bekler: kredi geçmişi ay olarak sayıdır, kredi türleri
veri setindeki metin biçimindedir ve temiz verideki 26 sütunun tamamı bulunur.
Formda sorulmayan sızıntı riskli sütunlar (Interest_Rate, Credit_Mix, Payment_Behaviour,
Changed_Credit_Limit, Monthly_Balance, Payment_of_Min_Amount) iki model tarafından
kullanılmaz ve boş bırakılır.

Model dosyaları açılmadan önce manifest dosyasındaki SHA-256 değerleriyle doğrulanır.
"""

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .random_forest_input import PredictionInput

APP = Path(__file__).resolve().parents[1]
ARTIFACTS = APP / "artifacts"
MANIFESTS = APP / "manifests"
CLASSES = ("Poor", "Standard", "Good")
N_FEATURES = 59
APP_CUSTOMER = "APP_USER"
# Formdaki "Diğer" seçeneği; temiz veride bilinmeyen meslek boş değerdir.
UNKNOWN_OCCUPATION = "Unknown"
PREPROCESSING_MODULES = (
    "credit_insight.preprocessing.credit_score_features",
    "credit_insight.preprocessing.credit_score_imputation",
    "credit_insight.preprocessing.outlier_treatment",
    "credit_insight.preprocessing.shared_outlier_pipeline",
)


class ArtifactError(RuntimeError):
    """Model dosyaları eksik, değişmiş veya çalışan ortamla uyumsuz."""


@dataclass(frozen=True)
class LocalExplanation:
    """Tek müşteri için tahmin edilen sınıfın SHAP katkıları (büyükten küçüğe)."""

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
class ModelPrediction:
    predicted_class: str
    probabilities: Mapping[str, float]
    confidence: float
    explanation: LocalExplanation | None = None


# ---------------------------------------------------------------- dosya doğrulama

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_manifest(key: str) -> dict:
    path = MANIFESTS / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ArtifactError(f"Manifest bulunamadı: manifests/{key}.json") from exc


def check_environment(manifest: dict, versions: Mapping[str, str]) -> None:
    """Kayıtlı nesneler, dışa aktarıldıkları paket sürümleriyle açılmalıdır."""
    mismatches = [name for name, expected in manifest["versions"].items()
                  if versions.get(name) != expected]
    if mismatches:
        details = ", ".join(f"{name} {versions.get(name)} (beklenen {manifest['versions'][name]})"
                            for name in mismatches)
        raise ArtifactError("Sürüm uyuşmazlığı: " + details)
    import importlib

    changed = []
    for module_name, expected in manifest["code_sha256"].items():
        module = importlib.import_module(module_name)
        if _sha256(Path(inspect.getfile(module)).read_bytes()) != expected:
            changed.append(module_name.rsplit(".", 1)[-1])
    if changed:
        raise ArtifactError("Preprocessing kodu modelin dışa aktarıldığı sürümden farklı: "
                            + ", ".join(changed) + ". Export scriptini yeniden çalıştırın.")


def read_verified(key: str, manifest: dict) -> dict[str, bytes]:
    """Tüm dosyaları okur ve hiçbirini açmadan önce SHA-256 değerlerini doğrular."""
    blobs = {}
    for name, expected in manifest["artifact_sha256"].items():
        path = ARTIFACTS / key / name
        try:
            blob = path.read_bytes()
        except OSError as exc:
            raise ArtifactError(
                f"{name} bulunamadı. Dosyaları streamlit_app/artifacts/{key}/ klasörüne "
                "scripts/export_streamlit_lr_mlp.py ile yerleştirin."
            ) from exc
        if _sha256(blob) != expected:
            raise ArtifactError(f"SHA-256 uyuşmazlığı: {key}/{name}. Dosyayı yeniden dışa aktarın.")
        blobs[name] = blob
    return blobs


def load_background(blob: bytes) -> np.ndarray:
    from io import BytesIO

    background = np.load(BytesIO(blob), allow_pickle=False)
    if background.ndim != 2 or background.shape[1] != N_FEATURES:
        raise ArtifactError("SHAP arka plan verisinin boyutu geçersiz.")
    return background


# ---------------------------------------------------------------- girdi dönüşümü

def loan_text(loans: tuple[str, ...] | None) -> str | None:
    """Kredi türlerini temiz verideki biçime çevirir: 'A', 'A, and B', 'A, B, and C'."""
    if not loans:
        return None
    if len(loans) == 1:
        return loans[0]
    return ", ".join(loans[:-1]) + ", and " + loans[-1]


def cleaned_panel(request: PredictionInput, schema: Mapping[str, str],
                  allowed_loans: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Form kayıtlarını temiz veri formatında aynı müşteriye ait aylık bir panele çevirir.

    Satırlar eskiden yeniye sıralıdır; son satır güncel kayıttır.
    """
    if not isinstance(request, PredictionInput):
        raise TypeError("PredictionInput bekleniyor.")
    allowed = set(allowed_loans)
    rows = []
    records = (*request.history, request.current)
    for index, (record, month) in enumerate(zip(records, request.months, strict=True)):
        values = asdict(record)
        loans = record.Type_of_Loan or ()
        unknown = [loan for loan in loans if loan not in allowed]
        if unknown:
            raise ValueError("Tanımsız kredi türü: " + ", ".join(unknown))
        values.update(
            Source_Row=index, ID=f"{APP_CUSTOMER}_{index}", Customer_ID=APP_CUSTOMER, Month=month,
            Occupation=None if record.Occupation in (None, UNKNOWN_OCCUPATION) else record.Occupation,
            Type_of_Loan=loan_text(loans),
        )
        rows.append({column: values.get(column) for column in schema})
    frame = pd.DataFrame(rows, columns=list(schema))
    for column, dtype in schema.items():
        if dtype == "object":
            frame[column] = frame[column].astype(object).where(frame[column].notna(), None)
        elif dtype == "Int64":
            frame[column] = pd.array(frame[column].to_numpy(dtype=object), dtype="Int64")
        else:
            frame[column] = frame[column].astype(dtype)
    return frame


def model_features(pipeline, panel: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    features = pipeline.transform_cleaned(panel.copy())
    if (list(features.columns) != names or len(features) != len(panel)
            or not np.isfinite(features.to_numpy(dtype=float)).all()):
        raise ArtifactError("Preprocessing çıktısında özellik sırası, satır sayısı veya değerler geçersiz.")
    return features.reset_index(drop=True)


# ---------------------------------------------------------------- tahmin ve açıklama

def check_probabilities(probabilities: np.ndarray) -> np.ndarray:
    if (probabilities.shape != (1, 3) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)):
        raise ArtifactError("Sınıf olasılıkları geçersiz.")
    return probabilities[0]


def explain(proba: Callable[[np.ndarray], np.ndarray], row: np.ndarray, background: np.ndarray,
            names: list[str], scores: np.ndarray, winner: int, shap_config: Mapping) -> LocalExplanation:
    """Holdout SHAP analiziyle aynı ayarlarla tek kayıt için Permutation SHAP hesaplar."""
    import shap

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.PermutationExplainer(proba, masker, feature_names=names,
                                         output_names=list(CLASSES), seed=shap_config["seed"])
    max_evals = shap_config["permutations"] * 2 * len(names) + 1
    result = explainer(row, max_evals=max_evals, silent=True)
    values = np.asarray(result.values)
    base = np.asarray(result.base_values)
    if (values.shape != (1, len(names), 3) or base.shape != (1, 3)
            or not np.allclose(base[0] + values[0].sum(axis=0), scores, atol=1e-6, rtol=0)):
        raise ArtifactError("SHAP katkıları model olasılıklarıyla doğrulanamadı.")
    items = zip(names, values[0, :, winner].tolist(), strict=True)
    ranked = tuple(sorted(items, key=lambda pair: abs(pair[1]), reverse=True))
    return LocalExplanation(CLASSES[winner], float(base[0, winner]), ranked)


def make_prediction(proba: Callable[[np.ndarray], np.ndarray], row: np.ndarray, *,
                    explanation_inputs: tuple | None = None) -> ModelPrediction:
    scores = check_probabilities(np.asarray(proba(row), dtype=float))
    winner = int(scores.argmax())
    explanation = None
    if explanation_inputs is not None:
        background, names, shap_config = explanation_inputs
        explanation = explain(proba, row, background, names, scores, winner, shap_config)
    return ModelPrediction(CLASSES[winner], MappingProxyType(dict(zip(CLASSES, scores.tolist()))),
                           float(scores[winner]), explanation)
