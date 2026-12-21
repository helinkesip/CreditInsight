"""Random Forest müşteri kaydı ve geçmiş doğrulamaları."""

import unittest
from dataclasses import fields, replace

from services.random_forest_input import CustomerRecord, PredictionInput


class RandomForestInputTests(unittest.TestCase):
    def setUp(self):
        self.record = CustomerRecord(
            Age=35, Num_Bank_Accounts=2, Num_Credit_Card=1, Num_of_Loan=0,
            Delay_from_due_date=-1, Num_of_Delayed_Payment=0, Num_Credit_Inquiries=1,
            Outstanding_Debt=0, Credit_Utilization_Ratio=10, Total_EMI_per_month=0,
            Annual_Income=0,
        )

    def test_valid_inputs(self):
        self.assertEqual(len(fields(self.record)), 21)
        self.assertIsNone(self.record.Monthly_Inhand_Salary)
        self.assertFalse(PredictionInput(current=self.record).history)
        current = replace(
            self.record, Annual_Income=None, Monthly_Inhand_Salary=3000, Num_of_Loan=1,
            Type_of_Loan=["Auto Loan"], Credit_Mix="Good", Interest_Rate=3,
            Monthly_Balance=-10, Changed_Credit_Limit=-3, Payment_Behaviour="High",
            Occupation="Doctor", Credit_History_Age=10, Amount_invested_monthly=50,
        )
        panel = PredictionInput(current=current, history=[self.record])
        self.assertEqual(panel.history, (self.record,))

    def test_invalid_inputs(self):
        cases = [
            (self.record, [
                dict(Age=True), dict(Age=None), dict(Age=20.5), dict(Annual_Income=None),
                dict(Interest_Rate=float("nan")), dict(Occupation=" "), dict(Outstanding_Debt=-1),
                dict(Num_of_Loan=1), dict(Type_of_Loan=["X"]), dict(Credit_History_Age=500),
                dict(Credit_Utilization_Ratio=101),
            ]),
            (PredictionInput(current=self.record), [dict(history=[{}]), dict(current=None)]),
        ]
        for instance, changes in cases:
            for change in changes:
                with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                    replace(instance, **change)
