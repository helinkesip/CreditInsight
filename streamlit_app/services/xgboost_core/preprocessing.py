"""Load the original V18 fitted objects and apply the frozen input contract."""
import hashlib
import json

from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ._vendor import cleaning_rules, credit_score_features, credit_score_imputation
from ._vendor.credit_insight.preprocessing import shared_outlier_pipeline

_V18_CLASSES = {
    ("credit_score_features", "FeaturePreprocessor"): credit_score_features.FeaturePreprocessor,
    ("credit_score_imputation", "CreditScoreImputer"): credit_score_imputation.CreditScoreImputer,
    ("credit_insight.preprocessing.shared_outlier_pipeline", "OutlierFeaturePreprocessor"):
        shared_outlier_pipeline.OutlierFeaturePreprocessor,
    ("credit_insight.preprocessing.shared_outlier_pipeline", "ChronologicalOutliers"):
        shared_outlier_pipeline.ChronologicalOutliers,
}
TEXT = {
    "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
    "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance", "Credit_History_Age",
    "Occupation", "Type_of_Loan", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour", "Customer_ID", "Month",
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class _V18Unpickler(NumpyUnpickler):
    """Resolve old pickle names inside this loader only."""

    def find_class(self, module, name):
        local = _V18_CLASSES.get((module, name))
        return local if local is not None else super().find_class(module, name)


def load_preprocessor(path, manifest):
    expected = manifest["V18_Initial_Artifact_SHA256"]["Preprocessor"]
    if sha256(path) != expected:
        raise ValueError("Preprocessing dosyası kayıtlı V18 artifact'iyle uyuşmuyor.")
    # joblib 1.6: read its compressed NumPy payload without process-wide module aliases.
    with path.open("rb") as handle, _validate_fileobject_and_memmap(handle, str(path), None) as (stream, _):
        if isinstance(stream, str):
            raise ValueError("V18 preprocessing paketi eski joblib dosya biçiminde.")
        pipe = _V18Unpickler(str(path), stream, ensure_native_byte_order=True).load()
    check_is_fitted(pipe.encoder_)
    if (not hasattr(pipe.outliers_, "medians_")
            or pipe.outliers_.fit_source_sha256_ != manifest["V18_Training_Row_SHA256"]
            or not hasattr(pipe.imputer_, "models_") or not pipe.imputer_.models_):
        raise ValueError("V18 train kapsamı veya fit edilmiş preprocessing durumu doğrulanamadı.")
    return pipe


def prepare_panel(frame, pipe, config, *, input_kind):
    if input_kind not in {"raw", "cleaned"}:
        raise ValueError("input_kind 'raw' veya 'cleaned' olmalıdır.")
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Boş olmayan, benzersiz sütunlu bir pandas DataFrame gönderin.")
    required = config["Required_Clean_Input"]
    panel = frame.copy()
    if "Source_Row" not in panel:
        panel["Source_Row"] = np.arange(len(panel))
    missing = set(required) - set(panel)
    if missing:
        raise ValueError(f"Zorunlu girdi sütunları eksik: {', '.join(sorted(missing))}")
    panel = panel.loc[:, required].reset_index(drop=True)
    if (panel[["Source_Row", "Customer_ID", "Month"]].isna().any().any() or not panel.Source_Row.is_unique
            or not panel.Month.isin(config["Month_Order"]).all() or panel.duplicated(["Customer_ID", "Month"]).any()):
        raise ValueError("Geçerli bir Month, benzersiz Source_Row ve müşteri–ay çifti gerekir.")
    if input_kind == "cleaned":
        return panel
    for name in panel:
        if name == "Source_Row":
            continue
        if name in TEXT:
            panel[name] = panel[name].map(str, na_action="ignore").astype(object).where(panel[name].notna(), np.nan)
        else:
            try:
                panel[name] = pd.to_numeric(panel[name])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name} için sayısal değer veya boş değer bekleniyor.") from error
    panel = cleaning_rules.clean_panel(panel.set_index("Source_Row"), pipe.metadata).reset_index()
    return panel.loc[:, required]
