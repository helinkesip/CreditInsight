"""Bağımsız bileşenler ve uygulama navigasyonu için arayüz testleri."""

import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from services import logistic_regression, mlp, xgboost


class PredictionTests(unittest.TestCase):
    def test_unavailable(self):
        with patch("services.registry.MODELS", (("Demo", "services"),)):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            self.assertFalse(app.metric)
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertIn("Entegrasyon bekleniyor", [c.value for c in app.caption])

    def test_independent_components(self):
        def first(data):
            st.metric("Deneme", data["Age"])
            data["Type_of_Loan"].clear()

        def second(data):
            st.metric("Tür sayısı", len(data["Type_of_Loan"]))

        def broken():
            raise RuntimeError("Synthetic component failure")

        entries = (("A", "services.xgboost"), ("B", "services.logistic_regression"),
                   ("C", "services.mlp"))
        with (
            patch("services.registry.MODELS", entries),
            patch.object(xgboost, "render_credit_card", first, create=True),
            patch.object(logistic_regression, "render_prediction", broken, create=True),
            patch.object(mlp, "render_credit_card", second, create=True),
        ):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            self.assertEqual(len(app.button), 2)
            app.button[0].click().run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual([m.value for m in app.metric], ["34", "2"])
            self.assertEqual(len(app.error), 1)

    def test_missing_dependency_is_local(self):
        entries = (("Missing", "services.nonexistent_demo"), ("Available", "services"))
        with patch("services.registry.MODELS", entries):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.error), 1)
            self.assertIn("Entegrasyon bekleniyor", [c.value for c in app.caption])

    def test_navigation(self):
        from app import PAGE_ROUTES

        app = AppTest.from_file("../app.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "CreditInsight")
        self.assertEqual([m.value for m in app.metric], ["100.000", "12.500", "4", "3"])
        self.assertEqual(len(PAGE_ROUTES), 6)
        for path, title, _ in PAGE_ROUTES:
            with self.subTest(page=title):
                page = app.switch_page(path).run()
                self.assertFalse(page.exception)
                if title == "Kredi Skoru Tahmini":
                    self.assertEqual(page.title[0].value, title)
                self.assertFalse(any(t.value == "CreditInsight" for t in page.title))
