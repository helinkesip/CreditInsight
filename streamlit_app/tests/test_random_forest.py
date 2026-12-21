"""RF servisi için sentetik kayıtlarla doğrulama. Gerçek müşteri verisi kullanılmaz."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from services import random_forest as rf
from services.random_forest_input import CustomerRecord, PredictionInput


def example():
    return CustomerRecord(
        Age=34, Num_Bank_Accounts=3, Num_Credit_Card=2, Num_of_Loan=0,
        Delay_from_due_date=-1, Num_of_Delayed_Payment=2, Num_Credit_Inquiries=1,
        Outstanding_Debt=500, Credit_Utilization_Ratio=31, Total_EMI_per_month=0,
        Annual_Income=60000,
    )


class AdapterTests(unittest.TestCase):
    def test_raw_format(self):
        current = replace(example(), Num_of_Loan=2, Credit_History_Age=62,
                          Type_of_Loan=["Auto Loan", "Personal Loan"])
        panel = rf.raw_panel(PredictionInput(current=current, history=[example()]))
        self.assertEqual(panel.shape, (2, 24))
        self.assertEqual(panel.Month.tolist(), ["January", "February"])
        self.assertEqual(panel.Source_Row.tolist(), [0, 1])
        self.assertEqual(panel.Customer_ID.nunique(), 1)
        self.assertEqual(panel.Type_of_Loan.iloc[1], "Auto Loan, and Personal Loan")
        self.assertEqual(panel.Credit_History_Age.iloc[1], "5 Years and 2 Months")
        self.assertTrue(panel.Monthly_Inhand_Salary.isna().all())
        self.assertTrue(panel.Amount_invested_monthly.isna().all())
        self.assertNotIn("Credit_Score", panel)

    def test_invalid_inputs(self):
        for months in (["January", "September"], ["July", "July"], ["April", "March"], ["April"]):
            with self.subTest(months=months), self.assertRaises(ValueError):
                PredictionInput(current=example(), history=[example()], months=months)
        with self.assertRaises(ValueError):
            PredictionInput(current=example(), history=[example()] * 8)
        with self.assertRaises(TypeError):
            rf.predict(None)
        with self.assertRaises(ValueError):
            replace(example(), Annual_Income=None)

    def test_missing_files(self):
        with patch.object(rf, "LOCAL", rf.REFERENCE / "missing"), patch.object(
            rf, "PORTABLE", rf.REFERENCE / "missing"
        ), self.assertRaisesRegex(rf.ArtifactError, "model.joblib"):
            rf.load_artifacts()

    def test_hash_failure_before_deserialization(self):
        original = rf._read

        def corrupted(path):
            return b"invalid" if path.name in rf.FILES else original(path)

        with (patch.object(rf, "_read", corrupted),
              patch.object(rf.Path, "is_file", return_value=True),
              patch.object(rf, "_load_verified") as loader):
            with self.assertRaisesRegex(rf.ArtifactError, "SHA-256"):
                rf.load_artifacts()
            loader.assert_not_called()

    def test_version_mismatch(self):
        with patch.object(rf.platform, "python_version", return_value="0.0"), self.assertRaisesRegex(
            rf.ArtifactError, "python"
        ):
            rf.load_artifacts()


@unittest.skipUnless(any((root / rf.FILES[0]).exists() for root in (rf.LOCAL, rf.PORTABLE)),
                     "Yerel R05 dosyaları gereklidir.")
class R05Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = rf.load_artifacts()

    def test_order_and_classes(self):
        r = self.resources
        self.assertIs(r, rf.load_artifacts())
        self.assertEqual(len(r.features), 59)
        self.assertEqual(tuple(r.model.feature_names_in_), r.features)
        self.assertEqual(tuple(r.pipeline.get_feature_names_out()), r.features)
        self.assertEqual(r.model.classes_.tolist(), [0, 1, 2])
        with self.assertRaises(rf.ArtifactError):
            rf._validate_schema(r.model, r.pipeline, r.features[::-1])
        wrong = SimpleNamespace(feature_names_in_=r.features, classes_=[2, 1, 0])
        with self.assertRaises(rf.ArtifactError):
            rf._validate_schema(wrong, r.pipeline, r.features)

    def test_single_and_repeat(self):
        record = replace(example(), Occupation="Doctor", Monthly_Inhand_Salary=4500,
                         Num_of_Loan=1, Type_of_Loan=["Auto Loan"], Total_EMI_per_month=80,
                         Credit_History_Age=62, Amount_invested_monthly=110)
        request = PredictionInput(current=record, months=["August"])
        first = rf.predict(request)
        second = rf.predict(request)
        self.assertEqual(first.predicted_class, second.predicted_class)
        self.assertEqual(tuple(first.probabilities), ("Poor", "Standard", "Good"))
        self.assertAlmostEqual(sum(first.probabilities.values()), 1.0, places=12)
        self.assertEqual(first.predicted_class, max(first.probabilities, key=first.probabilities.get))
        self.assertEqual(first.confidence, first.probabilities[first.predicted_class])
        np.testing.assert_allclose(list(first.probabilities.values()), list(second.probabilities.values()),
                                   atol=1e-12, rtol=0)

    def test_missing_optional(self):
        minimal = replace(example(), Annual_Income=None, Monthly_Inhand_Salary=4000)
        result = rf.predict(PredictionInput(current=minimal))
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)

    def test_history_last_row_only(self):
        previous = replace(example(), Credit_History_Age=62, Occupation="Doctor")
        current = replace(example(), Num_of_Loan=2, Type_of_Loan=["Auto Loan", "Personal Loan"])
        request = PredictionInput(current=current, history=[previous], months=["March", "May"])
        result = rf.predict(request)
        features = self.resources.pipeline.transform(rf.raw_panel(request))
        self.assertEqual(features.shape, (2, 59))
        expected = self.resources.model.predict_proba(features)[-1]
        np.testing.assert_allclose(list(result.probabilities.values()), expected, atol=1e-12, rtol=0)

    def test_unknown_loan(self):
        record = replace(example(), Num_of_Loan=1, Type_of_Loan=["Unknown Loan"])
        with self.assertRaisesRegex(ValueError, "kredi türü"):
            rf.predict(PredictionInput(current=record))
