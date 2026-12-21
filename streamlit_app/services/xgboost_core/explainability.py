"""Local TreeSHAP contributions on the three raw XGBoost class margins."""
from threading import RLock

import numpy as np
import xgboost as xgb
from packaging.version import Version
from scipy.special import softmax

from .prediction import LABELS


class LocalExplainer:
    def __init__(self, model, features, labels):
        import shap

        if Version(shap.__version__) < Version("0.52"):
            raise RuntimeError("Yerel SHAP için shap>=0.52 kullanın.")
        self.booster = model.get_booster()
        self.tree = shap.TreeExplainer(self.booster, model_output="raw", feature_perturbation="tree_path_dependent")
        self.features = features
        self.labels = labels
        self.lock = RLock()

    def explain(self, matrix, probabilities, selected):
        if matrix.columns.tolist() != self.features:
            raise ValueError("SHAP girdisinin özellik sırası V18 şemasıyla uyuşmuyor.")
        x = xgb.DMatrix(matrix.to_numpy(dtype=np.float32), feature_names=self.features)
        with self.lock:
            raw = self.booster.predict(x, output_margin=True, strict_shape=True)
            values = self.tree.shap_values(x, approximate=False, check_additivity=False)
            bias = np.array(self.tree.expected_value, dtype=float, copy=True)
        if isinstance(values, list):
            values = np.stack(values, axis=-1)
        n = len(matrix)
        if (values.shape != (n, len(self.features), len(LABELS)) or bias.shape != (len(LABELS),)
                or raw.shape != (n, len(LABELS)) or not np.isfinite(values).all()):
            raise ValueError("SHAP sınıf veya özellik ekseni V22 ile uyuşmuyor.")
        np.testing.assert_allclose(values.sum(axis=1, dtype=float) + bias, raw, atol=3e-4, rtol=2e-5)
        np.testing.assert_allclose(softmax(raw.astype(float), axis=1), probabilities, atol=2e-6, rtol=1e-5)
        top = []
        for i, code in enumerate(selected):
            impact = values[i, :, code]
            order = np.argsort(-np.abs(impact), kind="stable")[:5]
            top.append([
                {"Feature": self.features[j], "Feature_Label": self.labels[self.features[j]],
                 "SHAP_Contribution": float(impact[j])}
                for j in order
            ])
        return {"Class_Order": LABELS, "Features": self.features, "Output_Scale": "raw_margin",
                "SHAP_Values": values, "Base_Values": np.broadcast_to(bias, raw.shape).copy(),
                "Raw_Margins": raw, "Top_Contributions": top}
