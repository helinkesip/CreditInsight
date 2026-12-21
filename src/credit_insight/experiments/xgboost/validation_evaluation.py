"""Evaluate the frozen V18 bundle on the existing v1 validation panel only."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_recall_fscore_support

from .systematic_error_shap import HIST, LABELS, PROB, ROOT, TARGET, require, save, sha

BUNDLE = HIST / "V18"
OUT = HIST / "V20"
CLEAN = ROOT / "data/processed/cleaned/v1"
VAL_PATH = CLEAN / "val_cleaned.parquet"
TRAIN_KEYS_PATH = CLEAN / "train_cleaned.parquet"
VAL_INDICES = ROOT / "data/processed/splits/v1/val_indices.npy"
CLEAN_META = ROOT / "outputs/CreditScore_Preprocessing/10_Data_Cleaning/cleaning_results/cleaning_metadata.json"
SPLIT_META = ROOT / "outputs/CreditScore_EDA/split_metadata.json"
V17_OOF = HIST / "V17/oof_metrics.csv"
THRESHOLDS = {"Poor": 0.35, "Standard": 0.25, "Good": 0.45}
METHODS = ("V18_S02", "Argmax")
CODES = list(TARGET.values())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_validation(metadata, config):
    cleaning = read_json(CLEAN_META)
    split = read_json(SPLIT_META)
    require(split["split_version"] == "v1" and split["group_column"] == "Customer_ID",
            "Kayıtlı müşteri ayrımı farklı.")
    digest = sha(VAL_PATH)
    require(digest == cleaning["parquet_sha256"]["val"], "v1 temiz validation dosya özeti değişmiş.")
    val = pd.read_parquet(VAL_PATH)
    expected = np.load(VAL_INDICES, allow_pickle=False)
    require(expected.ndim == 1 and len(expected) == len(np.unique(expected)) == 15000
            and len(val) == split["splits"]["val"]["rows"] == 15000
            and val.Source_Row.is_unique and set(val.Source_Row) == set(expected),
            "Validation satır üyeliği kayıtlı 15K ayrımıyla uyuşmuyor.")
    require(val.Customer_ID.notna().all() and val.Customer_ID.nunique() == split["splits"]["val"]["customers"] == 1875
            and val.groupby("Customer_ID").size().eq(8).all(),
            "Validation müşteri kapsamı geçersiz.")
    ordered = val.sort_values(["Customer_ID", "Month"], key=lambda col: col.map(config["Month_Order"])
                              if col.name == "Month" else col)
    months = ordered.Month.map(config["Month_Order"]).groupby(ordered.Customer_ID).agg(tuple)
    require(months.map(lambda x: x == tuple(range(1, 9))).all() and set(val.Credit_Score) == set(LABELS),
            "Validation paneli müşteri-ay takvimi veya sınıf şemasıyla uyuşmuyor.")

    # The 70K panel is projected to identifiers solely for the separation check.
    train = pd.read_parquet(TRAIN_KEYS_PATH, columns=["Source_Row", "Customer_ID"])
    train_rows_sha = hashlib.sha256(np.asarray(train.Source_Row, dtype="<i8").tobytes()).hexdigest()
    require(len(train) == metadata["Training_Rows"] == 70000 and train.Source_Row.is_unique
            and train_rows_sha == metadata["Training_Row_SHA256"]
            and train.Customer_ID.notna().all() and train.Customer_ID.nunique() == metadata["Training_Customers"] == 8750,
            "Eğitim anahtarları V18 fit kapsamıyla uyuşmuyor.")
    require(set(train.Customer_ID).isdisjoint(val.Customer_ID) and set(train.Source_Row).isdisjoint(val.Source_Row),
            "Eğitim ve validation müşterileri veya kaynak satırları kesişiyor.")
    return val, dict(Split="v1/val", Rows=len(val), Customers=val.Customer_ID.nunique(), Training_Customers=8750,
                     Overlapping_Customers=0, Overlapping_Source_Rows=0, Validation_SHA256=digest,
                     Validation_Indices_SHA256=sha(VAL_INDICES), V18_Training_Row_SHA256=train_rows_sha)


def predict_validation():
    manifest = read_json(BUNDLE / "manifest.json")
    for file in ("metadata.json", "feature_names.json", "decision_thresholds.json", "inference_config.json",
                 "runtime/final_model_inference.py"):
        require(sha(BUNDLE / file) == manifest["Files"][file], f"V18 paket dosyası değişmiş: {file}")
    metadata = read_json(BUNDLE / "metadata.json")
    config = read_json(BUNDLE / "inference_config.json")
    features = read_json(BUNDLE / "feature_names.json")
    cut_file = read_json(BUNDLE / "decision_thresholds.json")
    require(config["Features"] == metadata["Features"] == features and len(set(features)) == 39
            and config["Class_Order"] == LABELS and config["Class_Mapping"] == TARGET
            and config["Params"] == metadata["Params"], "V18 model veya girdi şeması farklı.")
    require(cut_file["Method"] == "V17-S02" and cut_file["Thresholds"] == config["Thresholds"] == THRESHOLDS,
            "V18 kayıtlı karar eşikleri belirtilen nihai eşiklerle uyuşmuyor.")
    val, checks = load_validation(metadata, config)
    runtime = BUNDLE / "runtime"
    spec = importlib.util.spec_from_file_location("v20_frozen_v18_inference", runtime / "final_model_inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(runtime))
    try:
        spec.loader.exec_module(module)
        bundle = module.load_bundle(BUNDLE)
        policy = bundle.preprocessor.outliers_.metadata()
        require(policy == metadata["Outlier_Policy"]
                and policy["Fit_Source_SHA256"] == checks["V18_Training_Row_SHA256"], "V18 fit kapsamı değişmiş.")
        result = bundle.predict(val.drop(columns="Credit_Score"))
    finally:
        sys.path.remove(str(runtime))
    keys = ["Source_Row", "Customer_ID", "Month"]
    pd.testing.assert_frame_equal(result[keys], val[keys].reset_index(drop=True), check_dtype=False)
    probabilities = result[PROB].to_numpy(dtype=float)
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all()
            and np.allclose(probabilities.sum(axis=1), 1, atol=1e-6), "Model olasılıkları geçersiz.")
    result = result.rename(columns={"Predicted_Class": "V18_S02"})
    result["Argmax"] = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    result["True_Class"] = val.Credit_Score.to_numpy()
    return result, checks, manifest


def measure(predictions):
    y = predictions.True_Class.map(TARGET).to_numpy()
    p = predictions[PROB].to_numpy()
    probability_loss = log_loss(y, p, labels=CODES)
    summaries, classes, counts, errors = [], [], [], []
    for method in METHODS:
        pred = predictions[method].map(TARGET).to_numpy()
        tp = dict(Method=method, Rows=len(y), Accuracy=accuracy_score(y, pred), Log_Loss=probability_loss)
        for average in ("macro", "weighted"):
            precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=CODES, average=average,
                                                                      zero_division=0)
            tp.update({f"{average.title()}_Precision": precision, f"{average.title()}_Recall": recall,
                       f"{average.title()}_F1": f1})
        mat = confusion_matrix(y, pred, labels=CODES)
        require(mat.sum() == len(y) and (mat.sum(axis=1) > 0).all(), "Confusion matrix kapsamı farklı.")
        gaps = np.abs(y - pred)
        for name, gap in (("Adjacent", 1), ("Far", 2)):
            count = int((gaps == gap).sum())
            tp[f"{name}_Errors"] = count
            tp[f"{name}_Error_Rate"] = count / len(y)
        summaries.append(tp)
        pr, rc, f1, support = precision_recall_fscore_support(y, pred, labels=CODES, zero_division=0)
        classes.append(pd.DataFrame(dict(Method=method, Class=LABELS, Precision=pr, Recall=rc, F1=f1, Support=support)))
        for i, actual in enumerate(LABELS):
            for j, predicted in enumerate(LABELS):
                row = dict(Method=method, True_Class=actual, Predicted_Class=predicted, Count=int(mat[i, j]),
                           Row_Percent=100 * mat[i, j] / mat[i, :].sum())
                counts.append(row)
                if i != j:
                    errors.append(dict(**row, Distance=abs(i - j), Fraction_Of_All_Rows=mat[i, j] / len(y)))
    return pd.DataFrame(summaries), pd.concat(classes, ignore_index=True), pd.DataFrame(counts), pd.DataFrame(errors)


def development_comparison(summary):
    dev = pd.read_csv(V17_OOF).set_index("Scenario")
    require(dev.index.is_unique and {"S00", "S01", "S02"} <= set(dev.index)
            and dev.loc[["S00", "S01", "S02"], "Rows"].eq(70000).all(), "V17 geliştirme OOF özeti farklı.")
    methods = summary.set_index("Method")
    rows = []
    for scenario, method in (("S00", "Argmax"), ("S01", None), ("S02", "V18_S02")):
        record = dev.loc[scenario]
        row = dict(V17_Scenario=scenario, V17_OOF_Rows=int(record.Rows), V17_OOF_Macro_F1=record.Macro_F1,
                   V17_OOF_Accuracy=record.Accuracy, Validation_Method=method)
        if method:
            row.update(Validation_Rows=int(methods.at[method, "Rows"]), Validation_Macro_F1=methods.at[method, "Macro_F1"],
                       Validation_Accuracy=methods.at[method, "Accuracy"])
        rows.append(row)
    table = pd.DataFrame(rows)
    for score in ("Macro_F1", "Accuracy"):
        table[f"Validation_minus_V17_OOF_{score}"] = table[f"Validation_{score}"] - table[f"V17_OOF_{score}"]
    return table


def figures(matrices):
    figure_dir = OUT / "figures"
    figure_dir.mkdir(exist_ok=True)
    selected = matrices.loc[matrices.Method.eq("V18_S02")]
    for field, filename, title in [
        ("Count", "01_confusion_counts.png", "Nihai eşik yöntemi · kayıt sayıları"),
        ("Row_Percent", "02_confusion_row_percent.png", "Nihai eşik yöntemi · gerçek sınıf içi yüzdeler"),
    ]:
        grid = selected.pivot(index="True_Class", columns="Predicted_Class", values=field).loc[LABELS, LABELS]
        fig, ax = plt.subplots(figsize=(6.6, 5.2))
        colors = ax.imshow(grid, cmap="Blues", vmin=0, vmax=100 if field == "Row_Percent" else None)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                value = grid.iat[i, j]
                text = f"%{value:.1f}" if field == "Row_Percent" else f"{int(value):,}"
                ax.text(j, i, text, ha="center", va="center",
                        color="white" if value > .55 * colors.get_clim()[1] else "#20252a")
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set(title=title, xlabel="Tahmin", ylabel="Gerçek sınıf")
        fig.colorbar(colors, ax=ax, label="Yüzde" if field == "Row_Percent" else "Kayıt sayısı")
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)


def report(summary, comparison):
    final, argmax = (summary.set_index("Method").loc[name] for name in METHODS)
    dev = comparison.set_index("V17_Scenario")
    text = f"""# V20 · Bağımsız validation değerlendirmesi

V18 modeli ve fit edilmiş pipeline, kayıtlı 39 özellik sırası, FE01 ve Poor 0,35 / Standard 0,25 / Good 0,45 eşikleriyle 15.000 validation kaydında değerlendirildi. 1.875 validation müşterisi ile eğitim müşterileri arasında kesişim sıfırdır.

**Birincil sonuç · nihai eşikler**  
Accuracy **{final.Accuracy:.6f}**, Macro F1 **{final.Macro_F1:.6f}**, Weighted F1 **{final.Weighted_F1:.6f}** ve Log Loss **{final.Log_Loss:.6f}**. Komşu hata oranı %{100 * final.Adjacent_Error_Rate:.2f}, uzak hata oranı %{100 * final.Far_Error_Rate:.2f}. Oranların paydası 15.000 validation kaydıdır.

**Karşılaştırma · argmax**  
Accuracy {argmax.Accuracy:.6f}, Macro F1 {argmax.Macro_F1:.6f}. Nihai eşiklerin argmax’a göre Macro F1 farkı {final.Macro_F1 - argmax.Macro_F1:+.6f}. Her iki karar aynı özgün model olasılıklarına dayandığı için Log Loss eşittir.

V17 geliştirme OOF Macro F1 değerleri S00 için {dev.at['S00', 'V17_OOF_Macro_F1']:.6f}, S02 için {dev.at['S02', 'V17_OOF_Macro_F1']:.6f}. V17 S02 dış fold başına öğrenilmiş eşikler, V18 ise paketle sabitlenmiş global eşikler kullanır. OOF ve validation farklı değerlendirme kayıtlarına dayanır. Validation sonuçları model veya eşik seçiminde kullanılmadı.
"""
    save(OUT / "V20_Validation_Evaluation_Raporu.md", text)
    return text


def run():
    predictions, checks, manifest = predict_validation()
    summary, classes, matrices, error_directions = measure(predictions)
    comparison = development_comparison(summary)
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, table in {
        "validation_predictions.parquet": predictions, "metrics.csv": summary, "class_metrics.csv": classes,
        "confusion_matrices.csv": matrices, "error_directions.csv": error_directions,
        "v17_development_comparison.csv": comparison,
    }.items():
        save(OUT / filename, table)
    save(OUT / "metadata.json", dict(Primary_Method="V18_S02", Thresholds=THRESHOLDS, Validation=checks,
         Model_SHA256=manifest["Files"]["final_model.json"],
         Preprocessing_SHA256=manifest["Files"]["preprocessing_pipeline.joblib"],
         Inference_Config_SHA256=manifest["Files"]["inference_config.json"],
         V17_Development_Metrics_SHA256=sha(V17_OOF), Probability_Source="V18 unadjusted model probabilities"))
    text = report(summary, comparison)
    figures(matrices)
    return summary, classes, comparison, text
