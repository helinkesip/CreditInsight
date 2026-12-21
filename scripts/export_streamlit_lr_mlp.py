"""Nihai Logistic Regression ve MLP dosyalarını Streamlit arayüzüne aktarır.

Hiçbir model yeniden eğitilmez ya da fit edilmez. Script:

1. Nihai eğitim klasörlerindeki dosyaları streamlit_app/artifacts/<model>/ altına kopyalar.
2. SHAP için kullanılan 200 satırlık arka planı (train, seed 42) nihai SHAP scriptleriyle
   aynı şekilde üretir ve background.npy olarak kaydeder.
3. Kopyalanan dosyalarla holdout setini yeniden tahmin eder ve kayıtlı holdout test
   tahminleriyle aynı sonucu verdiğini doğrular. Doğrulama başarısızsa manifest yazılmaz.
4. Dosya hash'lerini, özellik listesini, sürümleri ve holdout metriklerini
   streamlit_app/manifests/<model>.json dosyasına yazar. Bu dosya Git'te tutulur;
   model dosyaları ise .gitignore nedeniyle repoya girmez.

Çalıştırma (repo kökünden, torch ve shap kurulu ortamla):
    python scripts/export_streamlit_lr_mlp.py
"""

import hashlib
import inspect
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from credit_insight.models.logistic_regression import EXTENDED_FEATURES
from credit_insight.models.mlp import MLP
from credit_insight.preprocessing import (
    credit_score_features,
    credit_score_imputation,
    outlier_treatment,
    shared_outlier_pipeline,
)
from credit_insight.preprocessing.credit_score_features import TARGET


ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data/processed/cleaned/v1"
HOLDOUT_RUN = ROOT / "outputs/Final_Test/holdout_20261221"
APP = ROOT / "streamlit_app"
HASHES = {
    "train": "d26212bf092a722c56e01e10910680512ceba777877cef08637277c1f7b6e441",
    "holdout": "d03edbf0eabd021746bcd1399a31db9e3075629478ecbb738fb1dc8bb22f8735",
}
CLASSES = ["Poor", "Standard", "Good"]
PROBA = ["proba_0", "proba_1", "proba_2"]
SEED = 42
N_BACKGROUND = 200
N_PERMUTATIONS = 5
MODELS = {
    "logistic_regression": {
        "title": "Logistic Regression",
        "run": ROOT / "outputs/LogisticRegression/final/20261221_162436",
        "files": ["model.joblib", "preprocessing_pipeline.joblib"],
        "holdout_key": "LR",
        "predictions": "LR_holdout_predictions.csv",
        "atol": 1e-8,
    },
    "mlp": {
        "title": "MLP",
        "run": ROOT / "outputs/MLP/final/20261221_161230",
        "files": ["model.pt", "scaler.joblib", "preprocessing_pipeline.joblib"],
        "holdout_key": "MLP",
        "predictions": "MLP_holdout_predictions.csv",
        "atol": 1e-5,
    },
}
# Kayıtlı preprocessing nesnesinin davranışını belirleyen kaynak dosyalar.
# Arayüz bu dosyalar değişirse modeli çalıştırmaz; export yeniden yapılmalıdır.
CODE_MODULES = (credit_score_features, credit_score_imputation, outlier_treatment,
                shared_outlier_pipeline)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_split(split: str) -> tuple[pd.DataFrame, pd.Series]:
    path = CLEANED / f"{split}_cleaned.parquet"
    if sha256(path) != HASHES[split]:
        raise ValueError(f"{split} dosyası doğrulanmış SHA-256 ile uyuşmuyor.")
    frame = pd.read_parquet(path)
    labels = frame.pop("Credit_Score").map(TARGET)
    if labels.isna().any():
        raise ValueError(f"{split} hedef etiketleri geçersiz.")
    return frame, labels


def code_hashes() -> dict[str, str]:
    return {module.__name__: sha256(Path(inspect.getfile(module))) for module in CODE_MODULES}


def features(frame: pd.DataFrame, pipeline, names: list[str]) -> pd.DataFrame:
    result = pipeline.transform_cleaned(frame.copy())
    if list(result.columns) != names:
        raise ValueError("Özellik adları veya sıraları nihai modelle uyuşmuyor.")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Model girdilerinde NaN veya sonsuz değer var.")
    return result.reset_index(drop=True)


def lr_runner(folder: Path, names: list[str]):
    model = joblib.load(folder / "model.joblib")
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("LR sınıf sırası beklenenden farklı.")

    def inputs(x: pd.DataFrame) -> np.ndarray:
        return x.to_numpy(dtype=float)

    def proba(x: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(np.asarray(x, dtype=float), columns=names))

    return inputs, proba


def mlp_runner(folder: Path, info: dict):
    model = MLP(input_dim=info["feature_count"], hidden_dims=tuple(info["architecture"][1:-1]),
                activation=info["activation"], dropout=info["dropout"],
                use_batch_norm=info["use_batch_norm"])
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    scaler = joblib.load(folder / "scaler.joblib")
    extended = info["extended_features"]

    def inputs(x: pd.DataFrame) -> np.ndarray:
        x = x.copy()
        x[extended] = scaler.transform(x[extended])
        return x.to_numpy(dtype=np.float32)

    @torch.no_grad()
    def proba(x: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.asarray(x, dtype=np.float32))
        return model.probabilities(model(tensor)).numpy().astype(np.float64)

    return inputs, proba


def export(key: str, spec: dict, train: pd.DataFrame, holdout: pd.DataFrame,
           report: dict) -> dict:
    source = spec["run"]
    info = json.loads((source / "training_info.json").read_text(encoding="utf-8"))
    names = info["feature_names"]
    if len(names) != 59 or info["target"] != dict(zip(CLASSES, range(3))):
        raise ValueError(f"{key}: özellik sayısı veya hedef eşlemesi beklenenden farklı.")
    if key == "mlp" and info["extended_features"] != EXTENDED_FEATURES:
        raise ValueError("MLP ölçekleme listesi kod tabanıyla uyuşmuyor.")

    target = APP / "artifacts" / key
    target.mkdir(parents=True, exist_ok=True)
    for name in spec["files"]:
        shutil.copy2(source / name, target / name)
        if sha256(source / name) != sha256(target / name):
            raise ValueError(f"{key}/{name} kopyalanırken değişti.")

    # Doğrulama, kaynak klasör yerine kopyalanan dosyalarla yapılır.
    pipeline = joblib.load(target / "preprocessing_pipeline.joblib")
    inputs, proba = lr_runner(target, names) if key == "logistic_regression" else mlp_runner(target, info)

    # SHAP scriptleriyle aynı arka plan: tüm train dönüştürülür, sonra aynı seed ile örneklenir.
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(len(train), N_BACKGROUND, replace=False))
    background = inputs(features(train, pipeline, names).iloc[rows])
    np.save(target / "background.npy", background, allow_pickle=False)

    saved = pd.read_csv(HOLDOUT_RUN / spec["predictions"])
    if not saved.Source_Row.equals(holdout.Source_Row.reset_index(drop=True)):
        raise ValueError(f"{key}: kayıtlı holdout tahminlerinin satır sırası farklı.")
    produced = proba(inputs(features(holdout, pipeline, names)))
    max_diff = float(np.abs(produced - saved[PROBA].to_numpy()).max())
    if max_diff > spec["atol"] or not (produced.argmax(1) == saved.y_pred.to_numpy()).all():
        raise ValueError(f"{key}: kopyalanan dosyalar kayıtlı holdout tahminlerini üretmiyor ({max_diff:.2e}).")

    metrics = {k: v for k, v in report["holdout"][spec["holdout_key"]].items() if k != "confusion_matrix"}
    ci = report["bootstrap_95ci"]
    versions = dict(pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                    joblib=joblib.__version__)
    if key == "mlp":
        versions["torch"] = torch.__version__.split("+")[0]
    files = [*spec["files"], "background.npy"]
    return {
        "model": spec["title"],
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_run": str(source.relative_to(ROOT)),
        "artifact_sha256": {name: sha256(target / name) for name in files},
        "code_sha256": code_hashes(),
        "versions": versions,
        "exported_with_python": platform.python_version(),
        "classes": CLASSES,
        "feature_names": names,
        "extended_features": info.get("extended_features"),
        "architecture": info.get("architecture"),
        "activation": info.get("activation"),
        "dropout": info.get("dropout"),
        "use_batch_norm": info.get("use_batch_norm"),
        "cleaned_schema": {column: str(dtype) for column, dtype in holdout.dtypes.items()},
        "shap": {"method": "PermutationExplainer", "masker": "Independent",
                 "background_rows": N_BACKGROUND, "background_source": "train (70k)",
                 "permutations": N_PERMUTATIONS, "seed": SEED, "output": "class probability"},
        "holdout": {"metrics": metrics,
                    "confusion_matrix": report["holdout"][spec["holdout_key"]]["confusion_matrix"],
                    "macro_f1_95ci": ci[f"{spec['holdout_key']}_f1"],
                    "qwk_95ci": ci[f"{spec['holdout_key']}_qwk"]},
        "export_check": {"holdout_rows": len(holdout), "max_abs_probability_diff": max_diff},
    }


def main() -> None:
    train, _ = load_split("train")
    holdout, _ = load_split("holdout")
    report = json.loads((HOLDOUT_RUN / "holdout_test_report.json").read_text(encoding="utf-8"))
    manifests = APP / "manifests"
    manifests.mkdir(exist_ok=True)
    for key, spec in MODELS.items():
        manifest = export(key, spec, train, holdout, report)
        path = manifests / f"{key}.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
        print(f"{spec['title']}: {len(manifest['artifact_sha256'])} dosya, "
              f"holdout max fark {manifest['export_check']['max_abs_probability_diff']:.2e} → {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
