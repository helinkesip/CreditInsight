"""Shared V18 scoring service for complete or partial customer histories."""
from functools import lru_cache
from pathlib import Path
from threading import RLock

from .xgboost_core import feature_engineering, prediction, preprocessing
from .xgboost_core.explainability import LocalExplainer

DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "xgboost"
_SERVICE_LOCK = RLock()


class XGBoostService:
    def __init__(self, artifacts):
        folder = Path(artifacts)
        required = ("manifest.json", "config.json", "features.json", "feature_labels.json",
                    "preprocessor.joblib", "model.json")
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError("XGBoost artifact eksik: " + ", ".join(missing))
        manifest = preprocessing.read_json(folder / "manifest.json")
        if manifest.get("Format") != "CreditInsigt-V18-Service-v1":
            raise ValueError("V18 servis artifact biçimi geçersiz.")
        for name in ("config.json", "features.json", "feature_labels.json"):
            if preprocessing.sha256(folder / name) != manifest["Files"][name]:
                raise ValueError(f"V18 artifact doğrulanamadı: {name}")
        self.config = preprocessing.read_json(folder / "config.json")
        self.features = preprocessing.read_json(folder / "features.json")
        self.feature_labels = preprocessing.read_json(folder / "feature_labels.json")
        if (self.features != self.config["Features"] or len(set(self.features)) != 39
                or list(self.feature_labels) != self.features or self.config["Class_Order"] != list(prediction.LABELS)
                or self.config["Class_Mapping"] != {label: i for i, label in enumerate(prediction.LABELS)}
                or self.config["Thresholds"] != prediction.THRESHOLDS):
            raise ValueError("V18 özellik sırası, Türkçe etiketler veya S02 eşikleri farklı.")
        self.preprocessor = preprocessing.load_preprocessor(folder / "preprocessor.joblib", manifest)
        self.model = prediction.load_model(folder / "model.json", self.config, manifest)
        self._explainer = None
        self._lock = RLock()

    def _get_explainer(self):
        with self._lock:
            if self._explainer is None:
                self._explainer = LocalExplainer(self.model, self.features, self.feature_labels)
            return self._explainer

    def _prepare(self, frame, input_kind):
        panel = preprocessing.prepare_panel(frame, self.preprocessor, self.config, input_kind=input_kind)
        return panel, feature_engineering.build_features(self.preprocessor, panel, self.features)

    def transform(self, frame, *, input_kind="raw"):
        """Return exactly the ordered V18 inputs, indexed by Source_Row."""
        return self._prepare(frame, input_kind)[1]

    def predict_batch(self, frame, *, input_kind="raw", explain=False):
        """Score supplied observations in input order. SHAP is optional and uses raw margins."""
        panel, matrix = self._prepare(frame, input_kind)
        results, selected = prediction.predict(self.model, matrix, panel, self.config["Thresholds"])
        if explain:
            details = self._get_explainer().explain(matrix, results[prediction.PROB_COLUMNS].to_numpy(), selected)
            results["Top_Contributions"] = details["Top_Contributions"]
            results["SHAP_Output_Scale"] = details["Output_Scale"]
        return results

    def predict_customer(self, observations, *, input_kind="raw", through_month=None, explain=False):
        """Score one customer's history, optionally cutting it off before future rows are processed."""
        if ("Customer_ID" not in observations or observations.Customer_ID.isna().any()
                or observations.Customer_ID.nunique() != 1):
            raise ValueError("Tekil tahminde tam olarak bir müşteri kimliği gerekir.")
        if through_month is not None:
            months = self.config["Month_Order"]
            if through_month not in months or "Month" not in observations:
                raise ValueError("through_month için geçerli bir V18 takvim ayı gerekir.")
            observed_months = observations.Month.map(months)
            if observed_months.isna().any():
                raise ValueError("Bilinmeyen takvim ayı var.")
            # Row IDs remain stable when a caller does not provide them.
            if "Source_Row" not in observations:
                observations = observations.assign(Source_Row=range(len(observations)))
            observations = observations.loc[observed_months.le(months[through_month])]
        return self.predict_batch(observations, input_kind=input_kind, explain=explain)

    def explain(self, frame, *, input_kind="raw"):
        """Return predictions, all three raw-margin explanations, and top five signed S02-class contributions."""
        panel, matrix = self._prepare(frame, input_kind)
        results, selected = prediction.predict(self.model, matrix, panel, self.config["Thresholds"])
        details = self._get_explainer().explain(matrix, results[prediction.PROB_COLUMNS].to_numpy(), selected)
        return results, details


@lru_cache(maxsize=4)
def _load_service(path):
    return XGBoostService(path)


def load_service(artifact_dir=None):
    """Reuse the model and the lazily constructed explainer for each artifact directory."""
    path = Path(artifact_dir or DEFAULT_ARTIFACTS).resolve()
    with _SERVICE_LOCK:
        return _load_service(path)



def render_credit_card(data):
    """Attach the frozen V18 service to the shared prediction form."""
    from .xgboost_view import render_card

    return render_card(data, load_service)
