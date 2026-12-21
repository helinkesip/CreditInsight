"""Uç değer düzeltmesini temiz panel ve fit kapsamıyla ilişkilendirir."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ...credit_score_features import FeaturePreprocessor

from . import outlier_treatment

POLICY = "credit-score-chronological-outliers-v1"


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


    def transform(self, imputed, cleaned):
        if not hasattr(self, "medians_"):
            raise ValueError("V18 uç değer dönüşümü fit edilmiş olmalıdır.")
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
        if not hasattr(self, "medians_"):
            raise ValueError("V18 uç değer dönüşümü fit edilmiş olmalıdır.")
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




    def transform_imputed(self, X, *, cleaned):
        corrected, _ = self.outliers_.transform(X, cleaned)
        return super().transform_imputed(corrected)

    def transform_cleaned(self, X):
        if self.imputer_ is None:
            raise ValueError("Temiz giriş için eğitimde fit edilmiş doldurucu gerekir.")
        return self.transform_imputed(self.imputer_.transform(X)[0], cleaned=X)
