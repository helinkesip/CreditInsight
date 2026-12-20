from functools import cache
from pathlib import Path

import pandas as pd


PANEL_PATH = Path(__file__).resolve().parents[3] / "data/processed/cleaned/v1/train_cleaned.parquet"
KEYS = ["Source_Row", "Customer_ID"]
MONTHS = "January February March April May June July August September October November December".split()
THRESHOLDS = {
    "Num_Bank_Accounts": 11,
    "Num_Credit_Card": 11,
    "Num_of_Delayed_Payment": 28,
    "Num_Credit_Inquiries": 17,
}
METHODS = {
    name: "median" if name == "Num_of_Delayed_Payment" else "last"
    for name in THRESHOLDS
}


@cache
def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL_PATH, columns=[*KEYS, "Month", *THRESHOLDS])
    panel["Month"] = panel["Month"].map({name: i for i, name in enumerate(MONTHS, 1)})
    if panel[[*KEYS, "Month"]].isna().any().any() or not panel["Source_Row"].is_unique:
        raise ValueError("Temiz panelde geçersiz anahtar, ay veya tekrarlanan Source_Row var.")
    if panel.duplicated(["Customer_ID", "Month"]).any():
        raise ValueError("Temiz panelde müşteri ve ay eşleşmesi benzersiz değil.")
    return panel.set_index(KEYS)


def reliable_observations(X: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    keys = pd.MultiIndex.from_frame(groups[KEYS])
    panel = load_panel()
    if len(keys) != len(X) or not keys.is_unique or not keys.isin(panel.index).all():
        raise ValueError("Fold satırları temiz panelle birebir eşleşmiyor.")

    rows = panel.loc[keys].reset_index()
    for name, limit in THRESHOLDS.items():
        observed = rows[name]
        missing = X[f"{name}_was_missing"].to_numpy(dtype=bool)
        mismatch = observed.notna() & observed.ne(X[name].to_numpy())
        if (observed.isna() != missing).any() or mismatch.any():
            raise ValueError(f"{name} değerleri veya eksiklik göstergeleri panelle uyuşmuyor.")
        rows[name] = observed.where(observed.between(0, limit) & ~missing)
    return rows.sort_values(["Customer_ID", "Month"])


def correct_outliers(
    X: pd.DataFrame,
    observations: pd.DataFrame,
    medians: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    result = X.copy()
    counts = {}
    customers = observations["Customer_ID"]
    for name, limit in THRESHOLDS.items():
        target = X[name].gt(limit).to_numpy(dtype=bool)
        prior = observations[name].astype(float).groupby(customers, sort=False).shift()
        grouped = prior.groupby(customers, sort=False)
        if METHODS[name] == "median":
            history = grouped.expanding().median().droplevel(0)
        else:
            history = grouped.ffill()
        replacements = history.reindex(range(len(X)))[target]
        result.loc[target, name] = replacements.fillna(medians[name]).to_numpy()
        counts[name] = {
            "corrected": int(target.sum()),
            "history": int(replacements.notna().sum()),
            "training_median": int(replacements.isna().sum()),
        }

    bank, card = "Num_Bank_Accounts", "Num_Credit_Card"
    changed = X[bank].gt(THRESHOLDS[bank]) | X[card].gt(THRESHOLDS[card])
    result.loc[changed, "Total_Accounts"] = result.loc[changed, bank] + result.loc[changed, card]
    counts["Total_Accounts"] = {"recomputed": int(changed.sum())}
    return result, counts
