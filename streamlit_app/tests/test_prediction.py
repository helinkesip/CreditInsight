"""Bağımsız bileşenler ve uygulama navigasyonu için arayüz testleri."""

import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from services import logistic_regression, mlp, random_forest, xgboost


class PredictionTests(unittest.TestCase):
    def test_unavailable(self):
        with patch("services.registry.MODELS", (("Demo", "services"),)):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.caption[0].value, "Hazır değil")

    def test_independent_components(self):
        def first():
            with st.form("first"):
                value = st.number_input("Tutar", value=0, key="first_amount")
                if st.form_submit_button("Hesapla"):
                    st.metric("Deneme", value)

        def second():
            with st.form("second"):
                st.text_input("Tutar", key="second_amount")
                st.form_submit_button("Göster")

        def broken():
            raise RuntimeError("Synthetic component failure")

        with (
            patch.object(random_forest, "render_prediction", first, create=True),
            patch.object(xgboost, "render_prediction", second, create=True),
            patch.object(logistic_regression, "render_prediction", broken, create=True),
            patch.object(mlp, "render_prediction", lambda: st.info("Demo"), create=True),
        ):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.button), 2)
            self.assertEqual(len(app.text_input), 1)
            app.number_input[0].set_value(42)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual([m.value for m in app.metric], ["42"])
            self.assertEqual(len(app.error), 1)
            self.assertIn("Demo", [item.value for item in app.info])

    def test_missing_dependency_is_local(self):
        entries = (("Missing", "services.nonexistent_demo"), ("Available", "services"))
        with patch("services.registry.MODELS", entries):
            app = AppTest.from_file("../pages/01_Credit_Prediction.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.error), 1)
            self.assertEqual(app.caption[0].value, "Hazır değil")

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
