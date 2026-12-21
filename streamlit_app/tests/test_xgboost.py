"""Integration parity tests against existing CreditInsigt artifacts, without fitting."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from streamlit_app.services.xgboost import DEFAULT_ARTIFACTS, load_service
from streamlit_app.services.xgboost_core.prediction import LABELS, PROB_COLUMNS, threshold_classes

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "outputs/CreditScore_Models/XGBoost"
CLEAN = ROOT / "data/processed/cleaned/v1"
KEYS = ["Source_Row", "Customer_ID", "Month"]


REFERENCE_INPUTS = [
    ART / "V20/validation_predictions.parquet",
    ART / "V21/holdout_predictions.parquet",
    CLEAN / "val_cleaned.parquet",
    CLEAN / "holdout_cleaned.parquet",
    ROOT / "data/raw/train.csv",
    DEFAULT_ARTIFACTS / "shap_results/holdout_shap.npz",
    DEFAULT_ARTIFACTS / "shap_results/anonymous_records.parquet",
]


@unittest.skipUnless(all(path.is_file() for path in REFERENCE_INPUTS),
                     "Local integration workspace intentionally omits customer reference data and SHAP archives.")
class XGBoostIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = load_service()
        cls.saved_val = pd.read_parquet(ART / "V20/validation_predictions.parquet").rename(
            columns={"V18_S02": "Predicted_Class"})
        cls.saved_holdout = pd.read_parquet(ART / "V21/holdout_predictions.parquet")
        inputs = cls.service.config["Required_Clean_Input"]
        cls.validation = pd.read_parquet(CLEAN / "val_cleaned.parquet", columns=inputs)
        cls.holdout = pd.read_parquet(CLEAN / "holdout_cleaned.parquet", columns=inputs)
        # Do not load raw names, SSNs, or targets.
        columns = set(inputs) - {"Source_Row"}
        cls.raw = pd.read_csv(ROOT / "data/raw/train.csv", usecols=lambda name: name in columns, low_memory=False)

    def raw_rows(self, source_rows):
        return self.raw.loc[source_rows].rename_axis("Source_Row").reset_index()

    def assert_predictions(self, actual, expected):
        actual = actual.set_index("Source_Row")
        expected = expected.set_index("Source_Row").loc[actual.index]
        pd.testing.assert_frame_equal(actual[["Customer_ID", "Month"]], expected[["Customer_ID", "Month"]])
        np.testing.assert_allclose(actual[PROB_COLUMNS], expected[PROB_COLUMNS], atol=2e-6, rtol=1e-5)
        np.testing.assert_array_equal(actual.Predicted_Class, expected.Predicted_Class)

    def test_frozen_feature_contract_and_cache(self):
        self.assertIs(self.service, load_service(DEFAULT_ARTIFACTS))
        self.assertEqual(len(self.service.features), 39)
        self.assertEqual(list(self.service.feature_labels), self.service.features)
        matrix = self.service.transform(self.validation.iloc[:32], input_kind="cleaned")
        self.assertEqual(matrix.columns.tolist(), self.service.features)
        with self.assertRaisesRegex(ValueError, "Annual_Income"):
            self.service.predict_batch(self.validation.drop(columns="Annual_Income").head(1), input_kind="cleaned")

    def test_all_validation_predictions(self):
        result = self.service.predict_batch(self.validation, input_kind="cleaned")
        self.assertEqual(len(result), 15000)
        self.assert_predictions(result, self.saved_val)

    def test_all_holdout_predictions(self):
        result = self.service.predict_batch(self.holdout, input_kind="cleaned")
        self.assertEqual(len(result), 15000)
        self.assert_predictions(result, self.saved_holdout)

    def test_all_raw_validation_and_holdout_predictions(self):
        for name, panel, stored in (("Validation", self.validation, self.saved_val),
                                    ("Holdout", self.holdout, self.saved_holdout)):
            with self.subTest(split=name):
                result = self.service.predict_batch(self.raw_rows(panel.Source_Row.to_numpy()))
                self.assertEqual(len(result), 15000)
                self.assert_predictions(result, stored)

    def test_raw_customer_and_batch_parity_and_prefix(self):
        # Project only predictor columns, then keep complete customer histories from the recorded validation partition.
        months = self.service.config["Month_Order"]
        customer_ids = self.validation.Customer_ID.drop_duplicates().head(4)
        cleaned = self.validation.loc[self.validation.Customer_ID.isin(customer_ids)]
        expected_rows = cleaned.Source_Row.to_numpy()
        raw = self.raw_rows(expected_rows)
        all_results = self.service.predict_batch(raw)
        self.assert_predictions(all_results, self.saved_val)
        for customer in customer_ids:
            panel = raw.loc[raw.Customer_ID.eq(customer)]
            single = self.service.predict_customer(panel)
            self.assert_predictions(single, all_results)
            prefix = self.service.predict_customer(panel, through_month="April")
            self.assertEqual(len(prefix), 4)
            self.assertTrue(prefix.Month.map(months).le(4).all())
            self.assert_predictions(prefix, single)

    def test_s02_fallback_and_priority(self):
        probabilities = [[.36, .32, .32], [.24, .30, .46], [.34, .24, .42], [.34, .33, .33]]
        self.assertEqual(threshold_classes(probabilities).tolist(), [0, 2, 2, 1])

    def test_local_shap_v22_and_additivity(self):
        folder = DEFAULT_ARTIFACTS / "shap_results"
        records = pd.read_parquet(folder / "anonymous_records.parquet")
        positions = records.groupby("S02_Class", sort=False).head(3).Row_Index.to_numpy()
        saved_rows = self.saved_holdout.iloc[positions].Source_Row
        selected = self.holdout.set_index("Source_Row", drop=False).loc[saved_rows].reset_index(drop=True)
        predictions, explanation = self.service.explain(selected, input_kind="cleaned")
        self.assert_predictions(predictions, self.saved_holdout)
        self.assertEqual(tuple(explanation["Class_Order"]), LABELS)
        self.assertEqual(explanation["SHAP_Values"].shape, (len(positions), 39, 3))
        with np.load(folder / "holdout_shap.npz", allow_pickle=False) as archive:
            for field, key in [("SHAP_Values", "shap_values"), ("Base_Values", "base_values"), ("Raw_Margins", "raw_margins")]:
                np.testing.assert_allclose(explanation[field], archive[key][positions], rtol=2e-5, atol=3e-4)
        np.testing.assert_allclose(explanation["Base_Values"] + explanation["SHAP_Values"].sum(axis=1, dtype=float),
                                   explanation["Raw_Margins"], rtol=2e-5, atol=3e-4)
        for contributions in explanation["Top_Contributions"]:
            self.assertEqual(len(contributions), 5)
            self.assertEqual([abs(x["SHAP_Contribution"]) for x in contributions],
                             sorted((abs(x["SHAP_Contribution"]) for x in contributions), reverse=True))
            self.assertTrue(all(x["Feature_Label"] == self.service.feature_labels[x["Feature"]] for x in contributions))
        self.assertIs(self.service._get_explainer(), self.service._get_explainer())


class XGBoostDeployment(unittest.TestCase):
    def test_frozen_model_without_reference_archive(self):
        service = load_service()
        self.assertIs(service, load_service())
        self.assertEqual(len(service.features), 39)
        self.assertEqual(list(service.feature_labels), service.features)
        self.assertFalse((DEFAULT_ARTIFACTS / "shap_results").exists())
        record = dict.fromkeys(service.config["Required_Clean_Input"], 1)
        record.update(Source_Row=0, Customer_ID="synthetic", Month="January", Occupation="Engineer",
                      Credit_History_Age="5 Years and 3 Months", Type_of_Loan="Personal Loan", Credit_Mix="Standard",
                      Payment_of_Min_Amount="Yes", Payment_Behaviour="High_spent_Small_value_payments")
        result, explanation = service.explain(pd.DataFrame([record]))
        self.assertEqual(len(result), 1)
        self.assertIn(result.Predicted_Class.iat[0], LABELS)
        self.assertEqual(explanation["SHAP_Values"].shape, (1, 39, 3))
        self.assertEqual(len(explanation["Top_Contributions"][0]), 5)


if __name__ == "__main__":
    unittest.main()
