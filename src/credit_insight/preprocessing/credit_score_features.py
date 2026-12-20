"""CreditInsight için katlama bazında öğrenilebilen özellik hazırlama."""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .credit_score_imputation import CreditScoreImputer, FIELDS, loan_items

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
CLEAN_FUNCTIONS = {
    "reconstruct_loan_list", "record", "normalize", "reject_invalid", "loan_check",
    "previous", "history", "decide", "chronological", "quality_ratio", "financial_check", "clean_features",
}
CLEAN_CONSTANTS = {"STRING_NUMERIC_COLS","NUM_REGEX","AGE","INC","LOAN","EMI","DUR","SAL",
                   "BANK","CARD","RATE","LATE","INQ"}


def cleaning_source(notebook):
    """Notebook 10'un tanımlarını alır. Analiz veya dosya işlemi çalıştırmaz."""
    import json
    cells = json.loads(Path(notebook).read_text("utf8"))["cells"]
    definitions = []
    names = set()
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in CLEAN_FUNCTIONS:
                definitions.append(ast.get_source_segment(source,node))
                names.add(node.name)
            if isinstance(node, ast.Assign):
                assigned = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n,ast.Name)}
                if assigned and assigned <= CLEAN_CONSTANTS:
                    definitions.append(ast.get_source_segment(source,node))
                    names.update(assigned)
    if names != CLEAN_FUNCTIONS | CLEAN_CONSTANTS:
        raise ValueError("Temizlik tanımları eksik veya kaynak notebook sürümü uyumsuz.")
    return "\n\n".join(definitions)


def apply_cleaning(frame, rule_source, metadata):
    """Yalnızca verilen müşteri paneline dondurulmuş temizleme kurallarını uygular."""
    indexed = frame.set_index("Source_Row")
    predictors = indexed.drop(columns=["ID","Name","SSN","Credit_Score"],errors="ignore")
    env = {"pd":pd,"np":np,"CODES":metadata["codes"],"LIMIT":metadata["thresholds"],
           "JUMP":metadata["jumps"],"MONTH_NUM":metadata["months"],"TYPES":frozenset(metadata["loan_types"])}
    exec(compile(rule_source,"credit_score_cleaning_v1","exec"),env)
    result,_ = env["clean_features"](predictors)
    for col in ["ID","Credit_Score"]:
        if col in indexed:
            result[col] = indexed[col]
    return result.reset_index()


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

    def fit(self, X, y=None):
        return self.fit_cleaned(apply_cleaning(X,self.rule_source,self.metadata))

    def fit_cleaned(self, X):
        imputer = CreditScoreImputer(self.metadata,hybrid_fields=self.hybrid_fields).fit(X)
        return self.fit_imputed(imputer.transform(X)[0],fitted_imputer=imputer)

    def fit_imputed(self, X, fitted_imputer=None):
        prepared,_ = feature_frame(X,self.metadata)
        return self.fit_engineered(prepared,fitted_imputer=fitted_imputer)

    def fit_engineered(self, prepared, fitted_imputer=None):
        """Ortak mühendislik çıktısında bu sürümün encoder ve scaler'ını fit eder."""
        if self.version not in {"tree_based","scaled"}:
            raise ValueError("Bilinmeyen özellik sürümü.")
        self.imputer_ = fitted_imputer
        risk = set(self.metadata["pending"])
        excluded = {**dict.fromkeys(IDENTIFIERS,"Kimlik / denetim bilgisi"),
                    "Credit_Score":"Yalnız hedef", "Month":"Kronoloji ve denetim",
                    "Type_of_Loan":"Liste durumuna, benzersiz sayıya ve tür göstergelerine dönüştürüldü"}
        excluded.update(dict.fromkeys(risk,"Karar anında erişim doğrulanmadı"))
        excluded.update({f+"_was_missing":"Riskli kaynak alanın eksiklik göstergesi" for f in risk})
        for feature,sources in RATIOS.items():
            if risk.intersection(sources):
                excluded[feature] = "Riskli kaynak alandan türetiliyor"
        selected = []
        aliases = {}
        for feature in prepared.columns:
            if feature in excluded:
                continue
            series = prepared[feature]
            if series.nunique(dropna=False) <= 1:
                excluded[feature] = "Eğitimde sabit veya tamamen eksik"
                continue
            for earlier in selected:
                left,right = series,prepared[earlier]
                if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
                    identical = np.array_equal(left.to_numpy(dtype=float,na_value=np.nan),
                                               right.to_numpy(dtype=float,na_value=np.nan),equal_nan=True)
                else:
                    identical = left.astype("object").equals(right.astype("object"))
                if identical:
                    excluded[feature] = "Eğitimde birebir tekrar"
                    aliases[feature] = earlier
                    break
            else:
                selected.append(feature)
        categorical = [f for f in selected if not pd.api.types.is_numeric_dtype(prepared[f])]
        binary = [f for f in selected if f in INDICATORS or f.startswith("Loan_Type_")]
        numeric = [f for f in selected if f not in categorical+binary]
        scaled = [f for f in numeric if f not in DISCRETE] if self.version=="scaled" else []
        unscaled = [f for f in numeric if f not in scaled]
        self.columns_ = selected
        self.blocks_ = dict(categorical=categorical,binary=binary,scaled=scaled,unscaled=unscaled)
        self.selection_ = [{"Feature":f,"Decision":"Çıkar" if f in excluded else "Koru",
            "Reason":excluded.get(f,"Eğitimde değişken ve ayrı girdi; yüksek korelasyonla otomatik eleme uygulanmadı"),
            "Duplicate_Of":aliases.get(f,"")} for f in dict.fromkeys([*prepared.columns,*sorted(IDENTIFIERS)])]
        self.selection_.extend(dict(Feature=f,Decision="Çıkar",Reason=reason,Duplicate_Of="")
                               for f,reason in REMOVED_FEATURES.items())
        self.encoder_ = ColumnTransformer([
            ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float64),categorical),
            ("scaled",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),scaled),
            ("num",SimpleImputer(strategy="median"),unscaled),
            ("bin","passthrough",binary),
        ],verbose_feature_names_out=False)
        training_matrix = self.encoder_.fit_transform(self._as_inputs(prepared))
        self.encoded_names_ = self.encoder_.get_feature_names_out()
        if len(set(self.encoded_names_))!=len(self.encoded_names_):
            raise ValueError("Kodlanmış özellik adları benzersiz olmalıdır.")
        retained = []
        search_order = np.argsort(self.encoded_names_)
        for i in search_order:
            name = self.encoded_names_[i]
            column = training_matrix[:,i]
            duplicate = next((j for j in retained if np.array_equal(column,training_matrix[:,j])),None)
            if duplicate is None and np.any(column!=column[0]):
                retained.append(i)
                continue
            explanation = "Kodlama sonrası eğitimde sabit" if duplicate is None else "Kodlama sonrası eğitimde birebir tekrar"
            entry = dict(Feature=name,Decision="Çıkar",Reason=explanation,
                         Duplicate_Of="" if duplicate is None else self.encoded_names_[duplicate])
            match = next((i for i,record in enumerate(self.selection_) if record["Feature"]==name),None)
            if match is None:
                self.selection_.append(entry)
            else:
                self.selection_[match] = entry
        self.feature_names_ = self.encoded_names_[retained]
        return self

    def _as_inputs(self, prepared):
        x = prepared[self.columns_].copy()
        for f in self.blocks_["binary"]:
            x[f] = x[f].astype("int8")
        for f in self.blocks_["scaled"]+self.blocks_["unscaled"]:
            x[f] = x[f].astype(float)
        return x

    def transform(self, X):
        return self.transform_cleaned(apply_cleaning(X,self.rule_source,self.metadata))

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

