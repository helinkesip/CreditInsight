"""Load trusted preprocessing artifacts saved before the package migration."""

import sys

import joblib


def load_preprocessing_artifact(path):
    """Retry only when joblib cannot resolve a legacy module name."""
    try:
        return joblib.load(path)
    except ModuleNotFoundError as exc:
        if exc.name not in ("credit_score_features", "credit_score_imputation"):
            raise

    from . import credit_score_features, credit_score_imputation

    aliases = {
        "credit_score_features": credit_score_features,
        "credit_score_imputation": credit_score_imputation,
    }
    added = {name: module for name, module in aliases.items() if name not in sys.modules}
    sys.modules.update(added)
    try:
        return joblib.load(path)
    finally:
        for name, module in added.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]
