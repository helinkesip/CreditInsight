"""Nihai Logistic Regression için SHAP açıklamaları.

Kayıtlı nihai LR modeli (outputs/LogisticRegression/final) holdout test setinin tamamı
üzerinde açıklanır. Hiçbir şey yeniden eğitilmez ya da fit edilmez:

- Preprocessing pipeline'ı ve model pipeline'ı kayıtlı dosyalardan yüklenir.
- Açıklama, modelin 59 girdi özelliği üzerinden yapılır. Ek standardizasyon ve 190
  polynomial özellik model pipeline'ının içinde üretildiği için bunların etkisi ilgili
  girdi özelliğine yansır. Böylece sonuçlar MLP ile aynı özellik listesinde karşılaştırılabilir.
- Arka plan (referans) örneklemi 70k train verisinden alınır.
- Açıklanan çıktı, her sınıfın tahmin olasılığıdır. SHAP etiket kullanmaz.
- MLP ile aynı yöntem kullanılır: Permutation SHAP, aynı seed, aynı arka plan, aynı holdout.
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from credit_insight.preprocessing.credit_score_features import TARGET


ROOT = Path(__file__).resolve().parents[3]
FINAL_RUN = ROOT / "outputs/LogisticRegression/final/20261221_162436"
OUTPUT_DIR = ROOT / "outputs/LogisticRegression/shap"
CLEANED = ROOT / "data/processed/cleaned/v1"
HASHES = {
    "train": "d26212bf092a722c56e01e10910680512ceba777877cef08637277c1f7b6e441",
    "holdout": "d03edbf0eabd021746bcd1399a31db9e3075629478ecbb738fb1dc8bb22f8735",
}
CLASSES = ["Poor", "Standard", "Good"]
SEED = 42
N_EXPLAIN = None  # None: holdout'un tamamı açıklanır
N_BACKGROUND = 200
N_PERMUTATIONS = 5
MAX_EVALS = N_PERMUTATIONS * 2 * 59 + 1


def load_split(split: str) -> tuple[pd.DataFrame, pd.Series]:
    path = CLEANED / f"{split}_cleaned.parquet"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[split]:
            raise ValueError(f"{split} dosyası doğrulanmış SHA-256 ile uyuşmuyor.")
        stream.seek(0)
        frame = pd.read_parquet(stream)
    labels = frame.pop("Credit_Score").map(TARGET)
    if labels.isna().any():
        raise ValueError(f"{split} hedef etiketleri geçersiz.")
    return frame, labels


def model_inputs(frame: pd.DataFrame, pipeline, names: list[str]) -> pd.DataFrame:
    features = pipeline.transform_cleaned(frame)
    if list(features.columns) != names:
        raise ValueError("Özellik adları veya sıraları nihai modelle uyuşmuyor.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Model girdilerinde NaN veya sonsuz değer var.")
    return features.reset_index(drop=True)


def main() -> None:
    info = json.loads((FINAL_RUN / "training_info.json").read_text(encoding="utf-8"))
    names = info["feature_names"]
    model = joblib.load(FINAL_RUN / "model.joblib")
    pipeline = joblib.load(FINAL_RUN / "preprocessing_pipeline.joblib")
    if list(model.classes_) != [0, 1, 2] or len(names) != 59:
        raise ValueError("Model sınıfları veya özellik sayısı beklenenden farklı.")

    def predict_proba(x: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(np.asarray(x, dtype=float), columns=names))

    rng = np.random.default_rng(SEED)
    train, _ = load_split("train")
    holdout, holdout_labels = load_split("holdout")

    background_rows = np.sort(rng.choice(len(train), N_BACKGROUND, replace=False))
    explain_rows = (
        np.arange(len(holdout)) if N_EXPLAIN is None
        else np.sort(rng.choice(len(holdout), N_EXPLAIN, replace=False))
    )

    # Pipeline müşteri geçmişini kullandığı için dönüşüm tüm split üzerinde yapılır, sonra örneklenir.
    background = model_inputs(train, pipeline, names).iloc[background_rows]
    X_holdout = model_inputs(holdout, pipeline, names)
    X = X_holdout.iloc[explain_rows].reset_index(drop=True)

    saved = pd.read_csv(ROOT / "outputs/Final_Test/holdout_20261221/LR_holdout_predictions.csv")
    if not np.allclose(predict_proba(X_holdout.to_numpy()), saved[["proba_0", "proba_1", "proba_2"]]):
        raise ValueError("Yüklenen model kayıtlı holdout tahminlerini üretmiyor.")

    masker = shap.maskers.Independent(background.to_numpy(), max_samples=N_BACKGROUND)
    explainer = shap.PermutationExplainer(
        predict_proba, masker, feature_names=names, output_names=CLASSES, seed=SEED
    )
    start = perf_counter()
    explanation = explainer(X.to_numpy(), max_evals=MAX_EVALS, silent=True)
    elapsed = perf_counter() - start

    values = explanation.values
    base_values = explanation.base_values
    probabilities = predict_proba(X.to_numpy())
    additivity_error = np.abs(base_values + values.sum(axis=1) - probabilities).max()
    if additivity_error > 1e-4:
        raise ValueError(f"SHAP toplamı model çıktısını vermiyor: {additivity_error:.2e}")

    samples = holdout.iloc[explain_rows][["Source_Row", "Customer_ID"]].reset_index(drop=True)
    samples["y_true"] = holdout_labels.iloc[explain_rows].to_numpy()
    samples["y_pred"] = probabilities.argmax(axis=1)
    samples[["proba_0", "proba_1", "proba_2"]] = probabilities

    mean_abs = np.abs(values).mean(axis=0)
    importance = pd.DataFrame(mean_abs, index=names, columns=CLASSES)
    importance["Mean"] = importance.mean(axis=1)
    importance = importance.sort_values("Mean", ascending=False).rename_axis("Feature")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = OUTPUT_DIR / timestamp
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / "shap_values.npy", values)
    np.save(folder / "base_values.npy", base_values)
    X.to_parquet(folder / "explained_inputs.parquet", index=False)
    samples.to_csv(folder / "explained_samples.csv", index=False)
    importance.to_csv(folder / "global_importance.csv")
    metadata = {
        "model_run": str(FINAL_RUN.relative_to(ROOT)),
        "explained_split": "holdout",
        "background_split": "train",
        "explained_features": "59 model input features (polynomial terms generated inside the model pipeline)",
        "explained_output": "class probabilities",
        "classes": CLASSES,
        "explainer": "PermutationExplainer",
        "masker": "Independent",
        "n_explained": len(explain_rows),
        "n_background": N_BACKGROUND,
        "n_permutations": N_PERMUTATIONS,
        "max_evals": MAX_EVALS,
        "seed": SEED,
        "parquet_sha256": HASHES,
        "additivity_max_error": float(additivity_error),
        "seconds": elapsed,
        "versions": {
            "shap": shap.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (folder / "shap_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"SHAP tamamlandı: {len(explain_rows)} örnek, {elapsed:.1f} sn | {folder}")


if __name__ == "__main__":
    main()
