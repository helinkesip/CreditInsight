"""Uç değer düzeltmesini temiz panel ve fit kapsamıyla ilişkilendirir."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from . import outlier_treatment
from .credit_score_features import FeaturePreprocessor

POLICY = "credit-score-chronological-outliers-v1"
MODULE_FILES = (
    "credit_insight/__init__.py",
    "credit_insight/preprocessing/__init__.py",
    "credit_insight/preprocessing/outlier_treatment.py",
    "credit_insight/preprocessing/shared_outlier_pipeline.py",
)


class ChronologicalOutliers(BaseEstimator):
    """Yedek medyanı bir kez öğrenir ve her paneli kendi geçmişiyle dönüştürür."""

    @staticmethod
    def _observations(imputed, cleaned):
        keys = outlier_treatment.KEYS
        columns = list(outlier_treatment.THRESHOLDS)
        positions = pd.MultiIndex.from_frame(imputed[keys])
        panel = cleaned.set_index(keys, verify_integrity=True)
        if not positions.is_unique or not positions.isin(panel.index).all():
            raise ValueError("Doldurulmuş ve temiz panelin kayıt anahtarları eşleşmiyor.")
        rows = panel.loc[positions, ["Month", *columns]].reset_index()
        if not np.array_equal(rows["Month"], imputed["Month"]):
            raise ValueError("Doldurulmuş ve temiz panelin ayları eşleşmiyor.")
        rows["Month"] = rows["Month"].map({m: i for i, m in enumerate(outlier_treatment.MONTHS, 1)})
        if rows[[*keys, "Month"]].isna().any().any() or rows.duplicated(["Customer_ID", "Month"]).any():
            raise ValueError("Temiz panelde geçersiz veya tekrarlanan müşteri-ay kaydı var.")
        for name, upper in outlier_treatment.THRESHOLDS.items():
            observed = rows[name]
            missing = imputed[f"{name}_was_missing"].to_numpy(dtype=bool)
            mismatch = observed.notna() & observed.ne(imputed[name].to_numpy())
            if (observed.isna() != missing).any() or mismatch.any():
                raise ValueError(f"{name}: kaynak değer veya eksiklik göstergesi uyuşmuyor.")
            rows[name] = observed.where(observed.between(0, upper) & ~missing)
        return rows.sort_values(["Customer_ID", "Month"])

    def fit(self, imputed, cleaned):
        observations = self._observations(imputed, cleaned)
        medians = observations[list(outlier_treatment.THRESHOLDS)].median()
        if medians.isna().any():
            raise ValueError("Eğitimde güvenilir uç değer yedeği hesaplanamadı.")
        self.medians_ = medians.to_dict()
        self.fit_source_sha256_ = hashlib.sha256(
            np.asarray(imputed.Source_Row, dtype="<i8").tobytes()
        ).hexdigest()
        return self

    def transform(self, imputed, cleaned):
        check_is_fitted(self, "medians_")
        frame = imputed.reset_index(drop=True).copy()
        observations = self._observations(frame, cleaned)
        cols = list(outlier_treatment.THRESHOLDS)
        # Geçmiş medyanı kesirli olabileceği için tamsayı panelindeki değerleri yuvarlama.
        frame[cols] = frame[cols].astype(float)
        transformed, counts = outlier_treatment.correct_outliers(frame, observations, self.medians_)
        # Türetilmiş hesap toplamı paylaşılan özellik işlevinde yeniden hesaplanır.
        transformed = transformed.drop(columns="Total_Accounts", errors="ignore")
        return transformed.set_axis(imputed.index), counts

    def metadata(self):
        check_is_fitted(self, "medians_")
        return {
            "Policy": POLICY,
            "Function_SHA256": hashlib.sha256(Path(outlier_treatment.__file__).read_bytes()).hexdigest(),
            "Thresholds": outlier_treatment.THRESHOLDS,
            "History_Methods": outlier_treatment.METHODS,
            "Training_Medians": self.medians_,
            "Fit_Source_SHA256": self.fit_source_sha256_,
        }


class OutlierFeaturePreprocessor(FeaturePreprocessor):
    """Eski FeaturePreprocessor nesnelerini etkilemeden ortak kuralı uygular."""

    def fit_imputed(self, X, fitted_imputer=None, *, cleaned):
        corrector = ChronologicalOutliers().fit(X, cleaned)
        corrected, _ = corrector.transform(X, cleaned)
        from .credit_score_features import feature_frame

        prepared, _ = feature_frame(corrected, self.metadata)
        return self.fit_engineered(prepared, fitted_imputer, outliers=corrector)

    def fit_engineered(self, prepared, fitted_imputer=None, *, outliers):
        check_is_fitted(outliers, "medians_")
        self.outliers_ = outliers
        return super().fit_engineered(prepared, fitted_imputer=fitted_imputer)

    def fit_cleaned(self, X):
        from .credit_score_imputation import CreditScoreImputer

        imputer = CreditScoreImputer(self.metadata, hybrid_fields=self.hybrid_fields).fit(X)
        return self.fit_imputed(imputer.transform(X)[0], fitted_imputer=imputer, cleaned=X)

    def transform_imputed(self, X, *, cleaned):
        corrected, _ = self.outliers_.transform(X, cleaned)
        return super().transform_imputed(corrected)

    def transform_cleaned(self, X):
        if self.imputer_ is None:
            raise ValueError("Temiz giriş için eğitimde fit edilmiş doldurucu gerekir.")
        return self.transform_imputed(self.imputer_.transform(X)[0], cleaned=X)
