"""RF sonuçları ve SHAP grafiği için sentetik arayüz testleri."""

import json
import re
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from services import random_forest as rf
from services.random_forest_input import CustomerRecord, PredictionInput
from services.random_forest_view import waterfall_rows


def screen():
    return AppTest.from_file("../pages/01_Credit_Prediction.py", default_timeout=45).run()


class ScreenTests(unittest.TestCase):
    def test_incomplete_and_invalid(self):
        app = screen()
        app.button[1].click().run()
        self.assertIn("Gerekli alanlar", app.warning[0].value)
        app.button[0].click().run()
        app.number_input(key="credit_Credit_History_Age").set_value(600)
        app.button[1].click().run()
        self.assertIn("yaş", app.warning[0].value)
        self.assertFalse(app.metric)
        self.assertFalse(app.get("vega_lite_chart"))
        self.assertFalse(app.exception)

    def test_repeated_loans(self):
        app = screen()
        app.button[0].click().run()
        app.number_input(key="credit_Num_of_Loan").set_value(3)
        app.text_input(key="credit_loan_counts").set_value("2, 1")
        with patch.object(rf, "predict", side_effect=rf.ArtifactError("Test")) as mock:
            app.button[1].click().run()
            record = mock.call_args.args[0].current
            self.assertEqual(record.Type_of_Loan, ("Auto Loan", "Auto Loan", "Personal Loan"))
            self.assertEqual(app.error[0].value, "Test")

    def test_additivity_failure(self):
        with patch("shap.TreeExplainer") as factory:
            factory.return_value.shap_values.return_value = np.zeros((1, 59, 3))
            factory.return_value.expected_value = np.zeros(3)
            with self.assertRaises(rf.ArtifactError):
                rf._explain(None, None, np.array([.3, .3, .4]), 2)


@unittest.skipUnless(any((p / rf.FILES[0]).exists() for p in (rf.PORTABLE, rf.LOCAL)),
                     "R05 dosyaları gerekli")
class LocalExplanationTests(unittest.TestCase):
    def setUp(self):
        # LR ve MLP kartları da metrik ve grafik ürettiği için bu testler yalnızca RF ekranını ölçer.
        entries = (("Random Forest", "services.random_forest"), ("XGBoost", "services.xgboost"))
        patcher = patch("services.registry.MODELS", entries)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_optional_fields_and_probability_bridge(self):
        app = AppTest.from_file("../app.py", default_timeout=45).run()
        app.switch_page("pages/01_Credit_Prediction.py").run()
        for field, value in dict(Age=34, Monthly_Inhand_Salary=4500.0,
                                 Outstanding_Debt=850.0, Total_EMI_per_month=0.0,
                                 Num_Bank_Accounts=3, Num_Credit_Card=2, Num_of_Loan=0,
                                 Credit_Utilization_Ratio=28.0, Num_Credit_Inquiries=2,
                                 Delay_from_due_date=-1, Num_of_Delayed_Payment=1).items():
            app.number_input(key="credit_" + field).set_value(value)
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("progress")), 3)
        panel = next(item for item in app.expander if "SHAP" in item.label)
        summary = panel.caption[0].value
        self.assertIn("Taban olasılık", summary)
        self.assertIn("59 özelliğin net katkısı", summary)
        self.assertIn("tahmin olasılığı", summary)
        base, change, final = [float(value.replace(",", "."))
                               for value in re.findall(r"[+-]?\d+,\d+", summary)]
        self.assertAlmostEqual(base + change, final, delta=.011)
        self.assertIn(app.metric[0].value, panel.label)
        app.number_input(key="credit_Credit_History_Age").set_value(700)
        app.button[1].click().run()
        self.assertTrue(app.warning)
        self.assertFalse(app.metric)
        self.assertFalse(app.get("vega_lite_chart"))

    def test_real_form_and_change(self):
        app = screen()
        app.button[0].click().run()
        self.assertEqual(app.number_input(key="credit_Age").value, 34)
        self.assertEqual(len(app.multiselect[0].value), 2)
        self.assertFalse(app.metric)
        results = []
        for debt, delay in [(1250.0, 4), (4400.0, 56)]:
            app.number_input(key="credit_Outstanding_Debt").set_value(debt)
            app.number_input(key="credit_Delay_from_due_date").set_value(delay)
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual([c.value for c in app.caption].count("Entegrasyon bekleniyor"), 1)
            bars = [bar.proto.text for bar in app.get("progress")]
            self.assertEqual(len(bars), 3)
            scores = [float(text.split("%")[1].replace(",", ".")) for text in bars]
            self.assertAlmostEqual(sum(scores), 100, delta=.02)
            self.assertEqual(app.metric[0].value, rf.CLASSES[np.argmax(scores)])
            results.append(app.metric[0].value)
            spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
            labels = spec["layer"][0]["encoding"]["y"]["sort"]
            self.assertEqual(len(labels), 8)
            self.assertIn("Diğer 54 özellik", labels)
        self.assertNotEqual(*results)

    def test_all_contributions(self):
        record = CustomerRecord(Age=34, Num_Bank_Accounts=3, Num_Credit_Card=2,
                                Num_of_Loan=0, Delay_from_due_date=4, Num_of_Delayed_Payment=2,
                                Num_Credit_Inquiries=3, Outstanding_Debt=1250,
                                Credit_Utilization_Ratio=31, Total_EMI_per_month=0,
                                Annual_Income=60000)
        for customer in (record, replace(record, Outstanding_Debt=4400, Delay_from_due_date=56)):
            request = PredictionInput(current=customer)
            result = rf.predict(request, explain=True)
            reference = rf.predict(request)
            e = result.explanation
            self.assertEqual(e.explained_class, reference.predicted_class)
            self.assertEqual(len(e.contributions), 59)
            self.assertEqual(len(e.top_five), 5)
            magnitudes = [abs(v) for _, v in e.contributions]
            self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))
            total = e.base_value + sum(v for _, v in e.top_five) + e.remainder
            self.assertAlmostEqual(total, reference.confidence, places=6)
            rows = waterfall_rows(e, {}, {}, {})
            self.assertAlmostEqual(rows.iloc[-1].end, 100 * reference.confidence, places=5)
            self.assertAlmostEqual(rows.iloc[-2].end-rows.iloc[-2].start, 100*e.remainder)
