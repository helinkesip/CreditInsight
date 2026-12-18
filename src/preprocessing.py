"""LendingClub V2 için kayıtlı eğitim parametreleriyle yeni gözlem hazırlama."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FINAL_ALLOWLIST = (
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "open_acc_6m",
    "open_act_il",
    "open_il_12m",
    "open_il_24m",
    "mths_since_rcnt_il",
    "total_bal_il",
    "il_util",
    "open_rv_12m",
    "open_rv_24m",
    "max_bal_bc",
    "all_util",
    "total_rev_hi_lim",
    "inq_fi",
    "total_cu_tl",
    "inq_last_12m",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl",
    "mort_acc",
    "mths_since_recent_bc",
    "mths_since_recent_bc_dlq",
    "mths_since_recent_inq",
    "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd",
    "num_actv_bc_tl",
    "num_actv_rev_tl",
    "num_bc_sats",
    "num_bc_tl",
    "num_il_tl",
    "num_op_rev_tl",
    "num_rev_accts",
    "num_rev_tl_bal_gt_0",
    "num_sats",
    "num_tl_120dpd_2m",
    "num_tl_30dpd",
    "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m",
    "pct_tl_nvr_dlq",
    "percent_bc_gt_75",
    "pub_rec_bankruptcies",
    "tax_liens",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "total_il_high_credit_limit",
)
INDICATOR_FIELDS = (
    "mths_since_last_record",
    "mths_since_recent_bc_dlq",
    "mths_since_last_major_derog",
    "mths_since_recent_revol_delinq",
    "mths_since_last_delinq",
    "mths_since_recent_inq",
    "mths_since_rcnt_il",
    "mo_sin_old_il_acct",
    "mths_since_recent_bc",
    "il_util",
    "bc_util",
    "percent_bc_gt_75",
    "bc_open_to_buy",
    "revol_util",
    "all_util",
    "num_tl_120dpd_2m",
)
INDICATORS = tuple(f"{field}_is_missing" for field in INDICATOR_FIELDS)
INPUTS = FINAL_ALLOWLIST + INDICATORS
TARGET = "credit_score_class"


def _read_params(directory, filename):
    path = Path(directory) / filename
    params = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(params, dict) or any(
        params.get(key) != value for key, value in {
            "features": list(FINAL_ALLOWLIST),
            "target": TARGET,
            "fit_year": 2016,
        }.items()
    ):
        raise ValueError(f"{filename} eğitim şemasıyla uyumsuz.")
    return params


def _vector(values):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(FINAL_ALLOWLIST),) or not np.isfinite(array).all():
        raise ValueError("66 sonlu sayısal parametre gerekli.")
    return array


def _load_medians(directory):
    params = _read_params(directory, "missing_values_params.json")
    medians = params.get("medians")
    if (
        params.get("strategy") != "median"
        or params.get("fit_source") != "train_selected.parquet"
        or params.get("indicator_fields") != list(INDICATOR_FIELDS)
        or params.get("indicator_names") != list(INDICATORS)
        or params.get("output_columns") != [*INPUTS, TARGET]
        or (params.get("missing_code"), params.get("observed_code")) != (1, 0)
        or not isinstance(medians, dict)
        or set(medians) != set(FINAL_ALLOWLIST)
    ):
        raise ValueError("Medyan veya gösterge tanımı geçersiz.")
    return pd.Series(_vector([medians[c] for c in FINAL_ALLOWLIST]), index=FINAL_ALLOWLIST)


def _load_scaler(directory):
    params = _read_params(directory, "standard_scaler_params.json")
    if (
        params.get("method") != "StandardScaler"
        or params.get("fit_source") != "train_imputed.parquet"
        or params.get("ddof") != 0
        or params.get("indicators") != list(INDICATORS)
        or params.get("column_order") != [*INPUTS, TARGET]
    ):
        raise ValueError("Ölçekleyici şeması geçersiz.")
    mean, var, scale = (_vector(params.get(k)) for k in ("mean", "var", "scale"))
    if (scale <= 0).any() or (var <= 0).any() or not np.allclose(
        scale, np.sqrt(var), rtol=1e-12, atol=0
    ):
        raise ValueError("Ölçek katsayıları ve varyanslar tutarsız.")
    return mean, scale


def prepare_new(frame, *, scaled=None, params_dir=DEFAULT_DIR):
    """66 ham girdiden 82 sütun üretir. Satır sırası ve indeks korunur.

    scaled=None iki sürümü (imputed, scaled) döndürür. False yalnız imputed,
    True yalnız scaled döndürür. Eksik ölçümler NaN olabilir. Eksik sütun,
    yinelenen sütun, hedef, kimlik ve önceden oluşturulmuş gösterge reddedilir.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Girdi bir pandas DataFrame olmalı.")
    if scaled is not None and not isinstance(scaled, bool):
        raise TypeError("scaled yalnızca True, False veya None olabilir.")
    if not frame.columns.is_unique or set(frame.columns) != set(FINAL_ALLOWLIST):
        raise ValueError("Tam olarak 66 benzersiz izinli girdi gerekli.")

    raw = frame.loc[:, list(FINAL_ALLOWLIST)]
    if any(dtype.kind in "bcmM" for dtype in raw.dtypes):
        raise ValueError("Mantıksal, karmaşık ve tarih türleri kabul edilmez.")
    numeric = raw.apply(pd.to_numeric, errors="raise")
    if any(dtype.kind in "bc" for dtype in numeric.dtypes):
        raise ValueError("Gerçek sayısal ölçümler gerekli.")
    x = numeric.astype("float64")
    if np.isinf(x.to_numpy()).any() or not x.isna().equals(raw.isna()):
        raise ValueError("Sonsuz değer veya geçersiz sayısal ifade.")

    flags = x.loc[:, list(INDICATOR_FIELDS)].isna().astype("uint8")
    flags.columns = INDICATORS
    filled = x.fillna(_load_medians(params_dir))
    if not np.isfinite(filled.to_numpy()).all():
        raise ValueError("Doldurma sonrası sonlu olmayan değer.")
    if scaled is not True:
        plain = pd.concat([filled, flags], axis=1)
        if scaled is False:
            return plain

    mean, scale = _load_scaler(params_dir)
    with np.errstate(over="ignore", invalid="ignore"):
        scores = (filled - mean) / scale
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Ölçekleme sonrası sonlu olmayan değer.")
    standardized = pd.concat([scores, flags], axis=1)
    return standardized if scaled else (plain, standardized)
