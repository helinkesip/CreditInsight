"""Regression tests for the V18 card in the shared prediction UI."""
import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from services import xgboost
from services.xgboost_view import form_panel, waterfall_rows
from services.xgboost_core.prediction import LABELS, PROB_COLUMNS, THRESHOLDS
from services.xgboost_core.preprocessing import prepare_panel

APP = Path(__file__).resolve().parents[1]
FORM = dict(Age=34, Occupation="Engineer", Annual_Income=60000.0, Monthly_Inhand_Salary=4500.0,
            Outstanding_Debt=1250.0, Total_EMI_per_month=320.0, Amount_invested_monthly=210.0,
            Num_Bank_Accounts=3, Num_Credit_Card=2, Num_of_Loan=2,
            Type_of_Loan=["Auto Loan", "Personal Loan"], Credit_Utilization_Ratio=31.5,
            Credit_History_Age=86, Num_Credit_Inquiries=3, Delay_from_due_date=4,
            Num_of_Delayed_Payment=2)


class XGBoostCardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = xgboost.load_service()

    def panel(self, **changes):
        return form_panel(dict(FORM, **changes), self.service.config, self.service.preprocessor.metadata["loan_types"])

    def test_synthetic_form_schema_decision_and_waterfall(self):
        panel = self.panel()
        matrix = self.service.transform(panel)
        self.assertEqual(matrix.shape, (1, 39))
        self.assertEqual(matrix.columns.tolist(), self.service.features)
        past = matrix.filter(regex=r"^FE01_")
        self.assertTrue(past.filter(regex=r"_Count$").eq(0).all().all())
        self.assertTrue(past.loc[:, ~past.columns.str.endswith("_Count")].isna().all().all())
        result, explanation = self.service.explain(panel)
        self.assertEqual(tuple(explanation["Class_Order"]), LABELS)
        prob = result[PROB_COLUMNS].iloc[0].to_numpy()
        eligible = [i for i, label in enumerate(LABELS) if prob[i] >= THRESHOLDS[label]]
        winner = max(eligible or range(3), key=prob.__getitem__)
        self.assertEqual(result.Predicted_Class.iat[0], LABELS[winner])
        np.testing.assert_allclose(explanation["Base_Values"] + explanation["SHAP_Values"].sum(axis=1),
                                   explanation["Raw_Margins"], atol=3e-4, rtol=2e-5)
        rows = waterfall_rows(LABELS[winner], explanation)
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows.title.iloc[-2], "Diğer 34 özellik")
        self.assertAlmostEqual(rows.end.iloc[-1], explanation["Raw_Margins"][0, winner])
        self.assertNotIn("pp", " ".join(rows.text))

    def test_missing_and_negative_delay(self):
        panel = self.panel(Annual_Income=None, Occupation=None, Amount_invested_monthly=None,
                           Credit_History_Age=None, Type_of_Loan=[], Delay_from_due_date=-7)
        self.assertEqual(len(panel), 1)
        self.assertTrue(pd.isna(panel.Annual_Income.iat[0]))
        self.assertTrue(pd.isna(panel.Type_of_Loan.iat[0]))
        cleaned = prepare_panel(panel, self.service.preprocessor, self.service.config, input_kind="raw")
        self.assertEqual(cleaned.Delay_from_due_date.iat[0], -7)
        self.assertIn(self.service.predict_batch(panel).Predicted_Class.iat[0], LABELS)

    def test_loan_form_variations(self):
        self.assertTrue(pd.isna(self.panel(Num_of_Loan=0, Type_of_Loan=[]).Type_of_Loan.iat[0]))
        self.assertEqual(self.panel(Num_of_Loan=3, Type_of_Loan=["Auto Loan"]).Type_of_Loan.iat[0],
                         "Auto Loan, Auto Loan, and Auto Loan")
        self.assertEqual(self.panel().Type_of_Loan.iat[0], "Auto Loan, and Personal Loan")
        with self.assertRaises(ValueError):
            self.panel(Type_of_Loan=["Gold Loan"])

    def test_unpickler_keeps_shared_modules_unchanged(self):
        names = ("credit_insight", "credit_insight.preprocessing",
                 "credit_insight.preprocessing.shared_outlier_pipeline",
                 "credit_score_features", "credit_score_imputation")
        for name in names[:3]:
            importlib.import_module(name)
        before = {name: sys.modules.get(name) for name in names}
        another = xgboost.XGBoostService(xgboost.DEFAULT_ARTIFACTS)
        self.assertEqual(another.features, self.service.features)
        self.assertEqual({name: sys.modules.get(name) for name in names}, before)

    def test_shared_form_in_real_app_session(self):
        app = AppTest.from_file(str(APP / "app.py"), default_timeout=25).run()
        self.assertFalse(app.exception)
        app.switch_page("pages/01_Credit_Prediction.py").run()
        app.button[0].click().run()
        app.button[1].click().run()
        self.assertFalse(app.exception)
        for name in ("Random Forest", "XGBoost", "Logistic Regression", "MLP"):
            self.assertIn(name, [section.value for section in app.subheader])
        self.assertTrue(any("FE01" in caption.value for caption in app.caption))
        self.assertFalse(any("XGBoost" in msg.value for msg in app.error))
        self.assertGreaterEqual(len(app.get("vega_lite_chart")), 1)


if __name__ == "__main__":
    unittest.main()
