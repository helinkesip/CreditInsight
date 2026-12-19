from pathlib import Path

import numpy as np
import pandas as pd


CV_DIR = Path(__file__).resolve().parents[3] / "data" / "processed" / "cv_ready" / "v1" / "scaled"


def validate_fold(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.DataFrame,
    train_groups: pd.DataFrame,
    val_groups: pd.DataFrame,
    feature_names: list[str],
) -> None:
    if len(feature_names) != 59:
        raise ValueError(f"feature_names.csv: expected 59 features, found {len(feature_names)}.")

    for split, X, y, groups in (
        ("train", X_train, y_train, train_groups),
        ("val", X_val, y_val, val_groups),
    ):
        if not len(X) == len(y) == len(groups):
            raise ValueError(f"{split}: row counts differ (X={len(X)}, y={len(y)}, groups={len(groups)}).")
        if X.columns.tolist() != feature_names:
            raise ValueError(f"{split}_X: feature names or order differ from feature_names.csv.")
        if not {"Source_Row", "Credit_Score"}.issubset(y.columns):
            raise ValueError(f"{split}_y must contain Source_Row and Credit_Score.")
        if not {"Source_Row", "Customer_ID"}.issubset(groups.columns):
            raise ValueError(f"{split}_groups must contain Source_Row and Customer_ID.")
        if not np.isfinite(X.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"{split}_X contains missing or infinite values.")
        for name, frame in (("y", y), ("groups", groups)):
            if frame.isna().any().any() or frame.isin([np.inf, -np.inf]).any().any():
                raise ValueError(f"{split}_{name} contains missing or infinite values.")
        if set(y["Credit_Score"]) != {0, 1, 2}:
            raise ValueError(f"{split}_y: Credit_Score must contain exactly the labels 0, 1, 2.")
        if not np.array_equal(y["Source_Row"], groups["Source_Row"]):
            raise ValueError(f"{split}: Source_Row values or order differ between y and groups.")

    if train_groups["Customer_ID"].isin(val_groups["Customer_ID"]).any():
        raise ValueError("Customer_ID overlap between training and validation sets.")


def load_fold(fold_number: int) -> dict[str, pd.DataFrame | pd.Series]:
    if type(fold_number) is not int or not 1 <= fold_number <= 5:
        raise ValueError("fold_number must be an integer from 1 to 5.")

    folder = CV_DIR / f"F{fold_number}"
    features = pd.read_csv(folder / "feature_names.csv")
    if "Feature" not in features:
        raise ValueError("feature_names.csv must contain the Feature column.")

    X_train = pd.read_parquet(folder / "train_X.parquet")
    y_train = pd.read_parquet(folder / "train_y.parquet")
    X_val = pd.read_parquet(folder / "val_X.parquet")
    y_val = pd.read_parquet(folder / "val_y.parquet")
    train_groups = pd.read_parquet(folder / "train_groups.parquet")
    val_groups = pd.read_parquet(folder / "val_groups.parquet")

    validate_fold(
        X_train, y_train, X_val, y_val, train_groups, val_groups, features["Feature"].tolist()
    )

    return {
        "X_train": X_train,
        "y_train": y_train["Credit_Score"],
        "X_val": X_val,
        "y_val": y_val["Credit_Score"],
        "train_groups": train_groups,
        "val_groups": val_groups,
    }
