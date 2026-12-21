"""Logistic Regression ve MLP servisleri için testler.

- Dönüştürücü testleri yalnızca Git'teki manifest dosyalarını kullanır.
- Model testleri streamlit_app/artifacts/ altında dışa aktarılmış dosyalar gerektirir.
- Holdout eşdeğerlik testi yerel temiz veri ve kayıtlı holdout test tahminlerini gerektirir:
  formdan girilen kayıtların, test edilen modelle birebir aynı tahmini verdiğini kanıtlar.
"""

import json
import shutil
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from services import logistic_regression as lr
from services import lr_mlp_common as common
from services import mlp
from services.lr_mlp_view import request_from_form
from services.random_forest_input import MONTHS, CustomerRecord, PredictionInput

ROOT = common.APP.parent
HOLDOUT = ROOT / "data/processed/cleaned/v1/holdout_cleaned.parquet"
SAVED = ROOT / "outputs/Final_Test/holdout_20261221"
SERVICES = (("LR", lr), ("MLP", mlp))
LEAKY = ("Interest_Rate", "Credit_Mix", "Changed_Credit_Limit", "Payment_Behaviour",
         "Monthly_Balance", "Payment_of_Min_Amount")
FORM = dict(Age=34, Occupation="Engineer", Annual_Income=60000.0, Monthly_Inhand_Salary=4500.0,
            Outstanding_Debt=1250.0, Total_EMI_per_month=320.0, Amount_invested_monthly=210.0,
            Num_Bank_Accounts=3, Num_Credit_Card=2, Num_of_Loan=2,
            Type_of_Loan=["Auto Loan", "Personal Loan"], Credit_Utilization_Ratio=31.5,
            Credit_History_Age=86, Num_Credit_Inquiries=3, Delay_from_due_date=4,
            Num_of_Delayed_Payment=2)


def manifest(key="logistic_regression"):
    return json.loads((common.MANIFESTS / f"{key}.json").read_text(encoding="utf-8"))


def artifacts_ready():
    return all((common.ARTIFACTS / key / name).is_file()
               for key in ("logistic_regression", "mlp") for name in manifest(key)["artifact_sha256"])


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.schema = manifest()["cleaned_schema"]
        self.loans = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
                      "Mortgage Loan", "Not Specified", "Payday Loan", "Personal Loan", "Student Loan"]
        self.record = CustomerRecord(**FORM)

    def test_manifests_match(self):
        lr_manifest, mlp_manifest = manifest(), manifest("mlp")
        for key in ("feature_names", "cleaned_schema", "code_sha256", "classes"):
            self.assertEqual(lr_manifest[key], mlp_manifest[key])
        self.assertEqual(len(lr_manifest["feature_names"]), 59)
        self.assertEqual(lr_manifest["classes"], list(common.CLASSES))
        self.assertNotIn("Credit_Score", self.schema)

    def test_loan_text(self):
        self.assertIsNone(common.loan_text(()))
        self.assertEqual(common.loan_text(("Auto Loan",)), "Auto Loan")
        self.assertEqual(common.loan_text(("Auto Loan", "Mortgage Loan")), "Auto Loan, and Mortgage Loan")
        self.assertEqual(common.loan_text(("A", "B", "C")), "A, B, and C")

    def test_single_row_panel(self):
        panel = common.cleaned_panel(PredictionInput(current=self.record), self.schema, self.loans)
        self.assertEqual(list(panel.columns), list(self.schema))
        self.assertEqual([str(t) for t in panel.dtypes], list(self.schema.values()))
        row = panel.iloc[0]
        self.assertEqual((row.Month, row.Customer_ID), ("January", common.APP_CUSTOMER))
        self.assertEqual(row.Type_of_Loan, "Auto Loan, and Personal Loan")
        self.assertEqual(row.Credit_History_Age, 86)
        self.assertTrue(panel[list(LEAKY)].isna().all().all())

    def test_optional_values_and_history(self):
        empty = replace(self.record, Occupation="Unknown", Num_of_Loan=0, Type_of_Loan=[],
                        Annual_Income=None, Credit_History_Age=None)
        panel = common.cleaned_panel(PredictionInput(current=self.record, history=[empty, empty],
                                                     months=["March", "May", "August"]),
                                     self.schema, self.loans)
        self.assertEqual(panel.Month.tolist(), ["March", "May", "August"])
        self.assertEqual(panel.Source_Row.tolist(), [0, 1, 2])
        self.assertTrue(panel.Occupation.iloc[:2].isna().all())
        self.assertTrue(panel.Type_of_Loan.iloc[:2].isna().all())
        self.assertTrue(pd.isna(panel.Credit_History_Age.iloc[0]))
        self.assertEqual(panel.Occupation.iloc[2], "Engineer")

    def test_invalid_inputs(self):
        odd = replace(self.record, Num_of_Loan=1, Type_of_Loan=["Gold Loan"])
        with self.assertRaises(ValueError):
            common.cleaned_panel(PredictionInput(current=odd), self.schema, self.loans)
        with self.assertRaises(TypeError):
            common.cleaned_panel(None, self.schema, self.loans)

    def test_form_request(self):
        request = request_from_form(dict(FORM, Num_of_Loan=3, Type_of_Loan=["Auto Loan"]))
        self.assertEqual(request.current.Type_of_Loan, ("Auto Loan",) * 3)
        with self.assertRaisesRegex(ValueError, "Gerekli alanlar"):
            request_from_form(dict(FORM, Age=None))
        with self.assertRaisesRegex(ValueError, "en fazla 9"):
            request_from_form(dict(FORM, Num_of_Loan=10, Type_of_Loan=["Auto Loan"]))
        with self.assertRaises(ValueError):
            request_from_form(dict(FORM, Num_of_Loan=3))


@unittest.skipUnless(artifacts_ready(), "Dışa aktarılmış LR/MLP dosyaları gerekli")
class ArtifactTests(unittest.TestCase):
    def test_prediction_and_explanation(self):
        request = PredictionInput(current=CustomerRecord(**FORM))
        for name, service in SERVICES:
            with self.subTest(model=name):
                result = service.predict(request, explain=True)
                plain = service.predict(request)
                self.assertEqual(dict(result.probabilities), dict(plain.probabilities))
                self.assertAlmostEqual(sum(result.probabilities.values()), 1, places=6)
                self.assertEqual(result.predicted_class, max(result.probabilities, key=result.probabilities.get))
                e = result.explanation
                self.assertEqual(e.explained_class, result.predicted_class)
                self.assertEqual(len(e.contributions), 59)
                self.assertEqual(len(e.top_five), 5)
                magnitudes = [abs(v) for _, v in e.contributions]
                self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))
                total = e.base_value + sum(v for _, v in e.top_five) + e.remainder
                self.assertAlmostEqual(total, result.confidence, places=6)
                self.assertEqual(service.predict(request, explain=True).explanation, e)

    def test_inputs_change_prediction(self):
        risky = CustomerRecord(**dict(FORM, Outstanding_Debt=4400.0, Delay_from_due_date=56,
                                      Num_of_Delayed_Payment=20, Num_Credit_Inquiries=12))
        for name, service in SERVICES:
            with self.subTest(model=name):
                good = service.predict(PredictionInput(current=CustomerRecord(**FORM)))
                bad = service.predict(PredictionInput(current=risky))
                self.assertGreater(bad.probabilities["Poor"], good.probabilities["Poor"])

    def test_tampered_file_is_rejected_before_loading(self):
        for name, service in SERVICES:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                shutil.copytree(common.ARTIFACTS / service.KEY, Path(folder) / service.KEY)
                target = Path(folder) / service.KEY / "preprocessing_pipeline.joblib"
                target.write_bytes(b"invalid" + target.read_bytes())
                service.load_artifacts.clear()
                with (patch.object(common, "ARTIFACTS", Path(folder)), patch("joblib.load") as loader,
                      self.assertRaisesRegex(common.ArtifactError, "SHA-256")):
                    service.load_artifacts()
                loader.assert_not_called()
                service.load_artifacts.clear()

    def test_version_mismatch(self):
        for name, service in SERVICES:
            with self.subTest(model=name):
                service.load_artifacts.clear()
                versions = dict(service._versions(), sklearn="0.0.0")
                with (patch.object(service, "_versions", return_value=versions),
                      self.assertRaisesRegex(common.ArtifactError, "sklearn")):
                    service.load_artifacts()
                service.load_artifacts.clear()


@unittest.skipUnless(artifacts_ready() and HOLDOUT.is_file() and SAVED.is_dir(),
                     "Holdout verisi ve kayıtlı holdout tahminleri gerekli")
class HoldoutEquivalenceTests(unittest.TestCase):
    """Formdan girilen gerçek holdout kayıtları, test edilen modelle aynı tahmini vermelidir."""

    N_CUSTOMERS = 40

    @staticmethod
    def record(row: pd.Series) -> CustomerRecord:
        values = {}
        for field in fields(CustomerRecord):
            value = row[field.name]
            if field.name in LEAKY or (not isinstance(value, str) and pd.isna(value)):
                value = None
            elif field.name == "Type_of_Loan":
                value = value.replace(", and ", ", ").split(", ")
            elif isinstance(value, np.integer):
                value = int(value)
            elif isinstance(value, np.floating):
                value = float(value)
            values[field.name] = value
        if values["Num_of_Loan"] == 0 and values["Type_of_Loan"] is None:
            values["Type_of_Loan"] = []
        return CustomerRecord(**values)

    def test_full_history_matches_saved_holdout_predictions(self):
        holdout = pd.read_parquet(HOLDOUT).drop(columns="Credit_Score")
        saved = {name: pd.read_csv(SAVED / f"{name}_holdout_predictions.csv").set_index("Source_Row")
                 for name, _ in SERVICES}
        schema = manifest()["cleaned_schema"]
        loans = lr.load_artifacts().pipeline.metadata["loan_types"]
        checked = 0
        for _, group in holdout.groupby("Customer_ID", sort=False):
            group = group.sort_values("Month", key=lambda s: s.map(MONTHS.index))
            try:
                records = [self.record(row) for _, row in group.iterrows()]
            except (TypeError, ValueError):
                continue  # Formun kabul etmeyeceği eksik veya tutarsız kayıtlar
            request = PredictionInput(current=records[-1], history=records[:-1], months=list(group.Month))
            panel = common.cleaned_panel(request, schema, loans)
            columns = [c for c in schema if c not in ("Source_Row", "ID", "Customer_ID", *LEAKY)]
            pd.testing.assert_frame_equal(panel[columns], group[columns].reset_index(drop=True))
            for name, service in SERVICES:
                reference = saved[name].loc[group.Source_Row.iloc[-1], ["proba_0", "proba_1", "proba_2"]]
                produced = list(service.predict(request).probabilities.values())
                np.testing.assert_allclose(produced, reference.to_numpy(dtype=float), rtol=0, atol=1e-5)
            checked += 1
            if checked == self.N_CUSTOMERS:
                break
        self.assertEqual(checked, self.N_CUSTOMERS)


@unittest.skipUnless(artifacts_ready(), "Dışa aktarılmış LR/MLP dosyaları gerekli")
class ScreenTests(unittest.TestCase):
    entries = (("Logistic Regression", "services.logistic_regression"), ("MLP", "services.mlp"))

    def test_cards_and_explanations(self):
        with patch("services.registry.MODELS", self.entries):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py", default_timeout=60).run()
            app.button[0].click().run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.metric), 2)
            self.assertEqual(len(app.get("progress")), 6)
            charts = app.get("vega_lite_chart")
            self.assertEqual(len(charts), 2)
            for chart in charts:
                spec = json.loads(chart.proto.spec)
                labels = spec["layer"][0]["encoding"]["y"]["sort"]
                self.assertEqual(len(labels), 8)
                self.assertIn("Diğer 54 özellik", labels)

    def test_incomplete_form(self):
        with patch("services.registry.MODELS", self.entries):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py", default_timeout=60).run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.warning), 2)
            self.assertFalse(app.metric)


if __name__ == "__main__":
    unittest.main()
