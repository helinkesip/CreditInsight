"""Müşteri-ay verisi için eğitimde fit edilen eksik değer doldurma kuralları."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOAN = "Num_of_Loan"
LIST = "Type_of_Loan"
INCOME = "Annual_Income"
SALARY = "Monthly_Inhand_Salary"
DURATION = "Credit_History_Age"
EMI = "Total_EMI_per_month"
INTEGER = {"Age", "Num_Bank_Accounts", "Num_Credit_Card", LOAN,
           "Num_of_Delayed_Payment", "Num_Credit_Inquiries", DURATION}
FORWARD = {"Age", "Num_Bank_Accounts", "Num_Credit_Card", "Num_Credit_Inquiries"}
HIST_MEDIAN = {"Interest_Rate", "Num_of_Delayed_Payment", "Changed_Credit_Limit"}
HIST_MODE = {"Occupation", "Credit_Mix"}
FOREST = {LOAN, EMI, "Amount_invested_monthly", "Monthly_Balance"}
FIELDS = sorted(INTEGER | FORWARD | HIST_MEDIAN | HIST_MODE | FOREST |
                {LIST, INCOME, SALARY, "Payment_Behaviour"})
DENIED = {"ID", "Customer_ID", "Source_Row", "Credit_Score", "Name", "SSN", "Month"}


def loan_items(text, allowed):
    """Listeyi kaynak biçimine geri çevirebildiğimizde türleri döndürür."""
    import re
    parts = re.split(r", (?:and )?", text)
    rebuilt = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]
    if rebuilt == text and all(part in allowed for part in parts):
        return parts
    return []


def reliable_frame(frame, metadata):
    """Notebook 10'un korunmuş şüphe kurallarını temiz görünümde yeniden kurar."""
    result = frame.copy()
    flags = pd.DataFrame(False, index=frame.index, columns=FIELDS)
    for feature, limit in metadata["thresholds"].items():
        if feature != LOAN:
            flags[feature] = frame[feature].gt(limit).fillna(False)
    allowed = set(metadata["loan_types"])
    lists = frame[LIST].dropna().map(lambda text: len(loan_items(text, allowed)))
    agreement = frame[LOAN].eq(lists.reindex(frame.index)) & lists.reindex(frame.index).gt(0)
    no_loan = frame[LOAN].eq(0) & frame[LIST].isna()
    flags[LOAN] = frame[LOAN].notna() & ~(agreement | no_loan).fillna(False)
    for feature in flags:
        result[feature] = result[feature].mask(flags[feature])
    return result, flags


def choose_mode(values):
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], value)) if counts else None


def chronological_history(series, customer, month, method, targets):
    """Her tahmin öncesindeki gözlemleri kullanır. Tahminler gözlem dizisine girmez."""
    answer = pd.Series(index=series.index, dtype=object if method == "mode" else float)
    locations = np.flatnonzero(targets.to_numpy())
    values, groups, months = series.to_numpy(), customer.to_numpy(), month.to_numpy()
    for pos in locations:
        earlier = np.arange(max(0, pos-8), pos)
        earlier = earlier[(groups[earlier] == groups[pos]) & (months[earlier] < months[pos])]
        earlier = earlier[pd.notna(values[earlier])]
        if not len(earlier):
            continue
        subset = values[earlier]
        if method == "mode":
            answer.iloc[pos] = choose_mode(subset)
        elif method == "median":
            answer.iloc[pos] = np.median(subset.astype(float))
        elif method == "calendar":
            answer.iloc[pos] = subset[-1] + months[pos] - months[earlier[-1]]
        else:
            answer.iloc[pos] = subset[-1]
    return answer


def sanitize(feature, values):
    result = np.asarray(values, dtype=float).copy()
    if feature in INTEGER:
        result = np.rint(result)
    valid = np.isfinite(result)
    if feature in INTEGER | {EMI, INCOME, SALARY, "Interest_Rate", "Amount_invested_monthly"}:
        valid &= result >= 0
    if feature == LOAN:
        valid &= result <= 9
    if feature == "Age":
        valid &= (result >= 0) & (result <= 120)
    return np.where(valid, result, np.nan)


def fit_forest(x, y, random_seed, scaled=False):
    eligible = np.flatnonzero(np.isfinite(y))
    rows = np.random.default_rng(random_seed).permutation(eligible)[:3500]
    forest = RandomForestRegressor(n_estimators=32, max_depth=11, min_samples_leaf=4,
                                   random_state=451, n_jobs=1)
    stages = [SimpleImputer(strategy="median", add_indicator=True)]
    # Yalnızca önceki deneydeki Random Forest aşamasını birebir karşılaştırmak için.
    if scaled:
        from sklearn.preprocessing import StandardScaler
        stages.append(StandardScaler())
    return make_pipeline(*stages, forest).fit(x[rows], y[rows])


class CreditScoreImputer:
    """Her eğitim katlamasında yeniden fit edilebilir müşteri paneli dönüşümü."""

    def __init__(self, cleaning_metadata, hybrid_fields=(), random_seed=1050):
        self.cleaning_metadata = cleaning_metadata
        self.hybrid_fields = frozenset(hybrid_fields)
        self.random_seed = random_seed

    def _order(self, frame):
        order = frame.assign(_month_order=frame.Month.map(self.cleaning_metadata["months"]))
        if order._month_order.isna().any() or order.Customer_ID.isna().any() or frame.Source_Row.duplicated().any():
            raise ValueError("Kaynak konumu, müşteri veya ay geçersiz.")
        if order.duplicated(["Customer_ID", "_month_order"]).any():
            raise ValueError("Aynı müşterinin ayı birden çok kez görülüyor.")
        return order.set_index("Source_Row").sort_values(["Customer_ID", "_month_order"])

    def fit(self, frame):
        ordered = self._order(frame)
        original, _ = reliable_frame(ordered, self.cleaning_metadata)
        denied = DENIED | set(self.cleaning_metadata["pending"]) | {"_month_order"}
        numeric = [f for f in frame.select_dtypes("number") if f not in denied and not f.endswith("_was_missing")]
        self.medians_ = {f: float(original[f].median()) for f in FIELDS if f in frame.select_dtypes("number")}
        self.predictors_ = {f: [name for name in numeric if name != f] for f in sorted(FOREST)}
        self.models_ = {}
        for f, cols in self.predictors_.items():
            self.models_[f] = fit_forest(original[cols].to_numpy(dtype=float, na_value=np.nan),
                                         original[f].to_numpy(dtype=float, na_value=np.nan),
                                         self.random_seed)
        return self

    def transform(self, frame):
        ordered = self._order(frame)
        observed, _ = reliable_frame(ordered, self.cleaning_metadata)
        out = ordered.copy()
        absent = ordered[FIELDS].isna()
        events = []

        def use(feature, values, name, tier):
            waiting = absent[feature] & out[feature].isna()
            idx = waiting.index[waiting]
            if np.isscalar(values):
                values = pd.Series(values, index=idx)
            values = values.reindex(idx).dropna()
            if feature in self.medians_:
                values = pd.Series(sanitize(feature, values), index=values.index).dropna()
                if feature in INTEGER:
                    values = values.astype("int64")
            out.loc[values.index, feature] = values
            if len(values):
                events.append(pd.DataFrame({"Source_Row": values.index, "Feature": feature,
                                            "Method": name, "Tier": tier}))

        def history(feature, series, method):
            return chronological_history(series, ordered.Customer_ID, ordered._month_order,
                                         method, absent[feature])

        for f in sorted(FORWARD):
            use(f, history(f, observed[f], "last"), "Son güvenilir değer", "Birincil")
        for f in sorted(HIST_MEDIAN):
            use(f, history(f, observed[f], "median"), "Geçmiş medyanı", "Birincil")
        for f in sorted(HIST_MODE):
            use(f, history(f, observed[f], "mode"), "Geçmiş modu", "Birincil")
            use(f, "Unknown", "Unknown", "Alternatif")
        for feature, other, factor in [(INCOME, SALARY, 12), (SALARY, INCOME, 1/12)]:
            converted = observed[other].where(observed[other].gt(0))*factor
            use(feature, converted, "Maaş × 12" if feature == INCOME else "Gelir ÷ 12", "Birincil")
            direct = observed[feature].where(observed[feature].gt(0))
            use(feature, history(feature, direct.combine_first(converted), "last"),
                "Güvenilir finansal geçmiş", "Alternatif")
        use(DURATION, history(DURATION, observed[DURATION], "calendar"), "Takvim ayı kuralı", "Birincil")
        use(LIST, pd.Series("No_Loan", index=observed.index).where(observed[LOAN].eq(0).fillna(False)),
            "Gözlemlenmiş sıfır adet → No_Loan", "Birincil")
        use(LIST, "Unknown", "Unknown", "Alternatif")
        use("Payment_Behaviour", "Unknown", "Unknown", "Birincil")

        for f, model in self.models_.items():
            if f in self.hybrid_fields:
                use(f, history(f, observed[f], "last"), "Son güvenilir değer", "Birincil")
            remaining = absent[f] & out[f].isna()
            if remaining.any():
                # Diğer modellerin ve geçmiş kurallarının tahminleri burada erişilebilir değildir.
                query = observed.loc[remaining, self.predictors_[f]].to_numpy(dtype=float, na_value=np.nan)
                use(f, pd.Series(model.predict(query), index=remaining.index[remaining]),
                    "Random Forest", "Alternatif" if f in self.hybrid_fields else "Birincil")
        for f, value in self.medians_.items():
            use(f, value, "Eğitim medyanı", "Alternatif")
        for f in FIELDS:
            out[f+"_was_missing"] = absent[f].astype("bool")
        audit = pd.concat(events, ignore_index=True) if events else pd.DataFrame(
            columns=["Source_Row", "Feature", "Method", "Tier"])
        return out.drop(columns="_month_order").loc[frame.Source_Row].reset_index(), audit

