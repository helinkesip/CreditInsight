
import pandas as pd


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
