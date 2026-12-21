"""Frozen V18 39-feature transformation and chronological FE01."""
import numpy as np
import pandas as pd


def build_features(preprocessor, cleaned_panel, features):
    """Apply the V09/V16 FE01 source correction and strictly prior-month statistics."""
    from ._vendor.credit_insight.preprocessing.outlier_treatment import THRESHOLDS
    from ._vendor.credit_score_features import feature_frame
    from ._vendor.credit_score_imputation import reliable_frame
    from ._vendor.temporal_credit_features import SOURCES, make_history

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
