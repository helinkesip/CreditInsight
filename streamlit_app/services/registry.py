"""Her modül kendi render_prediction() işlevini ve benzersiz form anahtarlarını yönetir."""

MODELS = (
    ("Random Forest", "services.random_forest"),
    ("XGBoost", "services.xgboost"),
    ("Logistic Regression", "services.logistic_regression"),
    ("MLP", "services.mlp"),
)
