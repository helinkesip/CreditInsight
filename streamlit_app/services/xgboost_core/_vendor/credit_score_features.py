"""CreditInsight için katlama bazında öğrenilebilen özellik hazırlama."""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .credit_score_imputation import FIELDS, loan_items

TARGET = {"Poor":0, "Standard":1, "Good":2}
IDENTIFIERS = {"Source_Row", "ID", "Customer_ID", "Name", "SSN"}
INDICATORS = [f+"_was_missing" for f in FIELDS]
FORMULAS = {
    "Debt_to_Annual_Income": "Outstanding_Debt / Annual_Income",
    "EMI_to_Salary": "Total_EMI_per_month / Monthly_Inhand_Salary",
    "Investment_to_Salary": "Amount_invested_monthly / Monthly_Inhand_Salary",
    "Balance_to_Salary": "Monthly_Balance / Monthly_Inhand_Salary",
    "Total_Accounts": "Num_Bank_Accounts + Num_Credit_Card",
    "Unique_Loan_Types": "Sırası ve tekrarları korunan listede benzersiz etiket sayısı",
    "Loan_List_Status": "Kaynak liste durumu: No_Loan, Unknown veya Known",
}
RATIOS = {
    "Debt_to_Annual_Income": ("Outstanding_Debt", "Annual_Income"),
    "EMI_to_Salary": ("Total_EMI_per_month", "Monthly_Inhand_Salary"),
    "Investment_to_Salary": ("Amount_invested_monthly", "Monthly_Inhand_Salary"),
    "Balance_to_Salary": ("Monthly_Balance", "Monthly_Inhand_Salary"),
}
REMOVED_FEATURES = {
    "Delayed_Payment_per_Loan": (
        "Eğitimde 8.056 sıfır payda ve 8.517 tanımsız değer vardı. "
        "Tanımsız değerlerin önceki sürümde eğitim medyanıyla doldurulması nedeniyle oran çıkarıldı."
    ),
}
DISCRETE = {
    "Age", "Num_Bank_Accounts", "Num_Credit_Card", "Num_of_Loan", "Delay_from_due_date",
    "Num_of_Delayed_Payment", "Num_Credit_Inquiries", "Credit_History_Age",
    "Total_Accounts", "Unique_Loan_Types",
}






def loan_feature_name(label):
    return "Loan_Type_" + re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def feature_frame(frame, metadata):
    result = frame.copy()
    suspect = pd.DataFrame(False,index=frame.index,columns=frame.columns)
    for feature, limit in metadata["thresholds"].items():
        if feature in frame:
            was_missing = frame.get(feature+"_was_missing",False)
            suspect[feature] = frame[feature].gt(limit).fillna(False) & ~was_missing
    diagnostics = []
    for f,(num,den) in RATIOS.items():
        numerator = frame[num].astype(float)
        denominator = frame[den].astype(float)
        sign = pd.Series(True,index=frame.index) if f=="Balance_to_Salary" else numerator.ge(0)
        safe = np.isfinite(numerator) & np.isfinite(denominator) & denominator.gt(0) & sign
        reliable = ~(suspect[num] | suspect[den])
        divider = denominator.where(safe & reliable)
        values = numerator.where(safe & reliable).div(divider)
        result[f] = values.where(np.isfinite(values))
        diagnostics.append(dict(Feature=f,Zero_Denominator=int(denominator.eq(0).sum()),
            Invalid_Or_Missing_Source=int((~safe & ~denominator.eq(0)).sum()),
            Suspicious_Source=int((safe & ~reliable).sum()),
            Imputed_Source=int((frame.get(num+"_was_missing",False)|frame.get(den+"_was_missing",False)).sum()),
            Undefined=int(result[f].isna().sum())))
    accounts = frame[["Num_Bank_Accounts","Num_Credit_Card"]].astype(float)
    reasonable = np.isfinite(accounts).all(axis=1)&accounts.ge(0).all(axis=1)
    reliable = ~suspect[accounts.columns].any(axis=1)
    result["Total_Accounts"] = accounts.sum(axis=1).where(reasonable & reliable)
    diagnostics.append(dict(Feature="Total_Accounts",Invalid_Or_Missing_Source=int((~reasonable).sum()),
        Suspicious_Source=int((reasonable & ~reliable).sum()),
        Imputed_Source=int((frame.Num_Bank_Accounts_was_missing|frame.Num_Credit_Card_was_missing).sum()),
        Undefined=int(result.Total_Accounts.isna().sum())))
    labels = tuple(metadata["loan_types"])
    allowed = set(labels)
    lists = frame.Type_of_Loan
    parsed = lists.map(lambda v: loan_items(v,allowed) if pd.notna(v) and v not in {"No_Loan","Unknown"} else [])
    status = np.select([lists.eq("No_Loan"),parsed.str.len().gt(0)],["No_Loan","Known"],default="Unknown")
    if (lists.eq("No_Loan") & (frame.Num_of_Loan_was_missing | frame.Num_of_Loan.ne(0))).any():
        raise ValueError("No_Loan için gözlemlenmiş sıfır kredi adedi gerekiyor.")
    result["Loan_List_Status"] = status
    unique = parsed.map(lambda parts: len(set(parts))).astype(float)
    result["Unique_Loan_Types"] = unique.where(result.Loan_List_Status.ne("Unknown"))
    for label in labels:
        result[loan_feature_name(label)] = parsed.map(lambda parts: label in parts).astype("int8")
    diagnostics.append(dict(Feature="Unique_Loan_Types",
        Invalid_Or_Missing_Source=int((result.Loan_List_Status=="Unknown").sum()),
        Undefined=int(result.Unique_Loan_Types.isna().sum())))
    return result,pd.DataFrame(diagnostics)


class FeaturePreprocessor(TransformerMixin, BaseEstimator):
    """Ham, temizlenmiş veya doldurulmuş müşteri panelinden model girdisi üretir."""

    def __init__(self, metadata, hybrid_fields=(), version="tree_based", rule_source=""):
        self.metadata = metadata
        self.hybrid_fields = hybrid_fields
        self.version = version
        self.rule_source = rule_source





    def _as_inputs(self, prepared):
        x = prepared[self.columns_].copy()
        for f in self.blocks_["binary"]:
            x[f] = x[f].astype("int8")
        for f in self.blocks_["scaled"]+self.blocks_["unscaled"]:
            x[f] = x[f].astype(float)
        return x


    def transform_cleaned(self, X):
        if self.imputer_ is None:
            raise ValueError("Temizlenmiş veri için fit edilmiş doldurucu gereklidir.")
        return self.transform_imputed(self.imputer_.transform(X)[0])

    def transform_imputed(self, X):
        prepared,_ = feature_frame(X,self.metadata)
        return self.transform_engineered(prepared)

    def transform_engineered(self, prepared):
        """Bu sürümün fit edilmiş dönüşümlerini ortak özellik tablosuna uygular."""
        matrix = pd.DataFrame(self.encoder_.transform(self._as_inputs(prepared)),
                              columns=self.encoded_names_,index=prepared.index)
        return matrix.loc[:,self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_.copy()

