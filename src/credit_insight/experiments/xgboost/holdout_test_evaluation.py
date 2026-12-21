"""Evaluate the frozen 70K V18 model on its independent v1 holdout split."""
import importlib.util
from itertools import combinations
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, log_loss, mean_absolute_error,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)

from . import validation_evaluation as v20
from .nested_feature_selection import row_digest
from .systematic_error_shap import HIST, LABELS, PROB, ROOT, TARGET, require, save, sha
from ._layout import source_key, source_sha

OUT = HIST / "V21"
HOLDOUT = v20.CLEAN / "holdout_cleaned.parquet"
INDICES = ROOT / "data/processed/splits/v1"
FEATURES = HIST / "V13/fixed_features/S04/feature_names.json"
KEYS = ["Source_Row", "Customer_ID", "Month"]
COUNTS = {"train": (70000, 8750), "val": (15000, 1875), "holdout": (15000, 1875)}
METRICS = ("Accuracy", "Macro F1", "Weighted F1", "Macro Precision", "Macro Recall",
           "ROC-AUC (Multiclass Macro OvR)", "Log Loss", "MAE", "Quadratic Weighted Kappa (QWK)")
CODES = list(TARGET.values())


def references():
    bundle = v20.BUNDLE
    marker = v20.read_json(bundle / "manifest.json")
    require(marker["Format"] == "CreditInsight-V18-v1", "Kayıtlı V18 paket biçimi farklı.")
    files = marker["Files"]
    for name in ("metadata.json", "feature_names.json", "inference_config.json", "decision_thresholds.json",
                 "runtime/final_model_inference.py"):
        require(sha(bundle / name) == files[name], f"V18 paket dosyası değişmiş: {name}")
    config = v20.read_json(bundle / "inference_config.json")
    meta = v20.read_json(bundle / "metadata.json")
    features = v20.read_json(FEATURES)
    thresholds = v20.read_json(bundle / "decision_thresholds.json")
    require(meta["Training_Rows"] == 70000 and meta["Training_Customers"] == 8750
            and len(set(config["Features"])) == features["Count"] == 39
            and config["Features"] == features["Features"] == v20.read_json(bundle / "feature_names.json") == meta["Features"]
            and config["Class_Order"] == LABELS and config["Class_Mapping"] == TARGET
            and config["Params"] == meta["Params"] and thresholds["Method"] == "V17-S02"
            and thresholds["Thresholds"] == config["Thresholds"] == v20.THRESHOLDS,
            "V18 fit kapsamı, V13-S04 girdi sırası veya S02 eşikleri farklı.")
    past = v20.read_json(v20.OUT / "metadata.json")
    require(past["Primary_Method"] == "V18_S02" and past["Thresholds"] == config["Thresholds"]
            and all(past[key] == files[name] for key, name in (
                ("Model_SHA256", "final_model.json"), ("Preprocessing_SHA256", "preprocessing_pipeline.joblib"),
                ("Inference_Config_SHA256", "inference_config.json"))),
            "V20 validation ölçümü bu sabit V18 paketiyle eşleşmiyor.")
    return config, meta, past, files


def read_splits(config, model_meta, prior):
    paths = {"train": v20.TRAIN_KEYS_PATH, "val": v20.VAL_PATH, "holdout": HOLDOUT}
    split = v20.read_json(v20.SPLIT_META)
    clean = v20.read_json(v20.CLEAN_META)
    require(split["split_version"] == "v1" and split["group_column"] == "Customer_ID",
            "Kayıtlı v1 müşteri ayrımı farklı.")
    panels, hashes, audits = {}, {}, []
    for name, path in paths.items():
        index_path = INDICES / f"{name}_indices.npy"
        data_sha, index_sha = sha(path), sha(index_path)
        require(data_sha == clean["parquet_sha256"][name], f"{name} temiz panel dosya özeti farklı.")
        hashes.update({path.relative_to(ROOT).as_posix(): data_sha, index_path.relative_to(ROOT).as_posix(): index_sha})
        rows, customers = COUNTS[name]
        # Only holdout is scored. Other partitions are projected to group and row identifiers.
        panel = pd.read_parquet(path) if name == "holdout" else pd.read_parquet(path, columns=KEYS[:2])
        expected = np.load(index_path, allow_pickle=False)
        require(len(panel) == rows == split["splits"][name]["rows"] == len(expected)
                and expected.ndim == 1 and len(np.unique(expected)) == rows
                and panel.Source_Row.is_unique and set(panel.Source_Row) == set(expected)
                and panel.Customer_ID.notna().all()
                and panel.Customer_ID.nunique() == customers == split["splits"][name]["customers"]
                and panel.groupby("Customer_ID").size().eq(8).all(), f"{name} üyeliği kayıtlı ayrımla uyuşmuyor.")
        panels[name] = panel
        audits.append(dict(Split=name, Rows=rows, Customers=customers))
    train, val, test = (panels[name] for name in ("train", "val", "holdout"))
    require(row_digest(train.Source_Row) == model_meta["Training_Row_SHA256"]
            and hashes[paths["train"].relative_to(ROOT).as_posix()] == model_meta["Sources_SHA256"][
                paths["train"].relative_to(ROOT).as_posix()], "70K eğitim paneli V18 fit kaydıyla uyuşmuyor.")
    require(prior["Validation"]["Split"] == "v1/val" and prior["Validation"]["Rows"] == len(val)
            and prior["Validation"]["Validation_SHA256"] == hashes[paths["val"].relative_to(ROOT).as_posix()]
            and prior["Validation"]["Validation_Indices_SHA256"] == hashes[
                (INDICES / "val_indices.npy").relative_to(ROOT).as_posix()],
            "V20 değerlendirme bölümü bağımsız validation kaydıyla uyuşmuyor.")
    for a, b in combinations(paths, 2):
        require(set(panels[a].Customer_ID).isdisjoint(panels[b].Customer_ID)
                and set(panels[a].Source_Row).isdisjoint(panels[b].Source_Row),
                f"{a} ile {b} arasında müşteri veya kaynak satırı kesişimi var.")
    months = test.Month.map(config["Month_Order"])
    require(months.notna().all() and months.groupby(test.Customer_ID).agg(
        lambda observed: tuple(sorted(observed)) == tuple(range(1, 9))).all()
        and set(test.Credit_Score) == set(LABELS), "Holdout müşteri-ay takvimi veya sınıfları farklı.")
    return test, audits, hashes


def predict_holdout(panel, config, model_meta):
    runtime = v20.BUNDLE / "runtime"
    spec = importlib.util.spec_from_file_location("v21_frozen_v18_inference", runtime / "final_model_inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(runtime))
    try:
        spec.loader.exec_module(module)
        bundle = module.load_bundle(v20.BUNDLE)
        require(bundle.metadata == config and bundle.preprocessor.outliers_.metadata() == model_meta["Outlier_Policy"]
                and bundle.preprocessor.outliers_.metadata()["Fit_Source_SHA256"] == model_meta["Training_Row_SHA256"],
                "Yüklenen model veya preprocessing V18 70K fit kaydıyla uyuşmuyor.")
        predicted = bundle.predict(panel.drop(columns="Credit_Score"))
    finally:
        sys.path.remove(str(runtime))
    pd.testing.assert_frame_equal(predicted[KEYS], panel[KEYS].reset_index(drop=True), check_dtype=False)
    return predicted.assign(True_Class=panel.Credit_Score.to_numpy())


def measure(predictions):
    y = predictions.True_Class.map(TARGET).to_numpy()
    decision = predictions.Predicted_Class.map(TARGET).to_numpy()
    p = predictions[PROB].to_numpy()
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y, decision, labels=CODES, average="macro", zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(y, decision, labels=CODES, average="weighted", zero_division=0)
    counts = confusion_matrix(y, decision, labels=CODES)
    require(counts.sum() == len(y) and (counts.sum(axis=1) > 0).all(), "Holdout confusion matrix kapsamı farklı.")
    gap = np.abs(y - decision)
    near, far = int((gap == 1).sum()), int((gap == 2).sum())
    scores = {
        "Accuracy": accuracy_score(y, decision), "Macro F1": macro_f1, "Weighted F1": weighted_f1,
        "Macro Precision": macro_p, "Macro Recall": macro_r,
        "ROC-AUC (Multiclass Macro OvR)": roc_auc_score(y, p, labels=CODES, multi_class="ovr", average="macro"),
        "Log Loss": log_loss(y, p, labels=CODES), "MAE": mean_absolute_error(y, decision),
        "Quadratic Weighted Kappa (QWK)": cohen_kappa_score(y, decision, labels=CODES, weights="quadratic"),
        "Adjacent Error Count": near, "Adjacent Error Rate": near / len(y),
        "Far Error Count": far, "Far Error Rate": far / len(y),
    }
    p_, r_, f1_, support = precision_recall_fscore_support(y, decision, labels=CODES, zero_division=0)
    aucs = {label: roc_auc_score(y == k, p[:, k]) for k, label in enumerate(LABELS)}
    by_class = pd.DataFrame(dict(Class=LABELS, Precision=p_, Recall=r_, F1=f1_, Support=support,
                                 ROC_AUC_OvR=[aucs[label] for label in LABELS]))
    cells = []
    for i, actual in enumerate(LABELS):
        for j, predicted in enumerate(LABELS):
            cells.append(dict(True_Class=actual, Predicted_Class=predicted, Count=int(counts[i, j]),
                              Row_Percent=float(100 * counts[i, j] / counts[i].sum()), Distance=abs(i - j)))
    matrix = pd.DataFrame(cells)
    return scores, by_class, matrix, y, p


def compare_v20(holdout_scores):
    path = v20.OUT / "train_validation_comparison.csv"
    if not path.is_file():
        raise FileNotFoundError("V20 train_validation_comparison.csv bulunamadı. V20’nin son karşılaştırma hücresini çalıştırın.")
    stored = pd.read_csv(path).set_index("Metric", verify_integrity=True)
    require(set(METRICS) <= set(stored.index)
            and np.isfinite(stored.loc[list(METRICS), ["Train", "Validation"]].to_numpy()).all(),
            "V20 karşılaştırma tablosunda gerekli metrikler ve skorlar bulunamadı.")
    registered = pd.read_csv(v20.OUT / "metrics.csv").set_index("Method", verify_integrity=True).loc["V18_S02"]
    for metric in ("Accuracy", "Macro F1", "Weighted F1", "Macro Precision", "Macro Recall", "Log Loss"):
        np.testing.assert_allclose(stored.at[metric, "Validation"], registered[metric.replace(" ", "_")], rtol=0, atol=1e-10)
    comparison = stored.loc[list(METRICS), ["Train", "Validation"]].reset_index()
    comparison["Holdout Test"] = comparison.Metric.map(holdout_scores)
    gap = comparison.loc[comparison.Metric.isin(("Macro F1", "Accuracy"))].copy()
    gap["Train–Validation Gap"] = gap.Train - gap.Validation
    gap["Train–Test Gap"] = gap.Train - gap["Holdout Test"]
    validation_matrix = pd.read_csv(v20.OUT / "confusion_matrices.csv").query("Method == 'V18_S02'")
    require(len(validation_matrix) == 9 and validation_matrix.Count.sum() == 15000
            and set(validation_matrix.True_Class) == set(validation_matrix.Predicted_Class) == set(LABELS),
            "V20 eşik tabanlı confusion matrix kaydı eksik.")
    validation_count = validation_matrix.pivot(index="True_Class", columns="Predicted_Class", values="Count").loc[LABELS, LABELS]
    np.testing.assert_allclose(np.trace(validation_count) / 15000, registered.Accuracy, atol=1e-10, rtol=0)
    return comparison, gap[["Metric", "Train–Validation Gap", "Train–Test Gap"]], validation_matrix

def draw_matrix(ax, table, field, vmax, title):
    matrix = table.pivot(index="True_Class", columns="Predicted_Class", values=field).loc[LABELS, LABELS]
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    cutoff = .55 * image.get_clim()[1]
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            value = matrix.iat[i, j]
            text = f"{int(value):,}" if field == "Count" else f"%{value:.1f}"
            ax.text(j, i, text, ha="center", va="center", color="white" if value > cutoff else "#20252a")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(title=title, xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf")
    return image


def figures(holdout, validation, comparison, by_class, y, p, scores):
    folder = OUT / "holdout_figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, filename):
        fig.savefig(folder / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    for field, filename, title in (
        ("Count", "01_holdout_confusion_counts.png", "Holdout · kayıt sayıları"),
        ("Row_Percent", "02_holdout_confusion_row_percent.png", "Holdout · satır bazında yüzdeler"),
    ):
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        im = draw_matrix(ax, holdout, field, 100 if field == "Row_Percent" else None, title)
        fig.colorbar(im, ax=ax, label="Yüzde" if field == "Row_Percent" else "Kayıt sayısı")
        finish(fig, filename)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    draw_matrix(axes[0], validation, "Row_Percent", 100, "V20 validation")
    im = draw_matrix(axes[1], holdout, "Row_Percent", 100, "Holdout test")
    fig.colorbar(im, ax=axes, label="Gerçek sınıf içindeki yüzde")
    finish(fig, "03_validation_holdout_confusion.png")

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    auc = by_class.set_index("Class").ROC_AUC_OvR
    grid = np.linspace(0, 1, 1001)
    interpolated = []
    for code, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(y == code, p[:, code])
        interpolated.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, label=f"{label} · AUC {auc[label]:.3f}")
    macro_auc = scores["ROC-AUC (Multiclass Macro OvR)"]
    ax.plot(grid, np.mean(interpolated, axis=0), "--", color="#222222", label=f"Makro OvR · AUC {macro_auc:.3f}")
    ax.plot([0, 1], [0, 1], ":", color="#999999")
    ax.set(title="Holdout · sınıf bazlı ROC eğrileri", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    finish(fig, "04_holdout_roc.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    table = comparison.set_index("Metric")
    palette = ["#797d81", "#256b89", "#bf693c"]
    table.drop(index=["Log Loss", "MAE"]).plot.barh(ax=axes[0], color=palette, legend=True)
    axes[0].set(title="V18 · Train, validation ve holdout skorları", xlabel="Skor · yüksek daha iyi", ylabel="")
    table.loc[["Log Loss", "MAE"]].plot.barh(ax=axes[1], color=palette, legend=False)
    axes[1].set(xlabel="Kayıp veya hata · düşük daha iyi", ylabel="")
    finish(fig, "05_train_validation_holdout_metrics.png")


def report(scores, comparison, gaps):
    macro = gaps.set_index("Metric").loc["Macro F1"]
    accuracy = gaps.set_index("Metric").loc["Accuracy"]
    summary = comparison.set_index("Metric")
    text = f"""# V21 · Bağımsız holdout test değerlendirmesi

70.000 train kaydında fit edilmiş V18 modeli, aynı preprocessing, 39 sıralı girdi ve sabit S02 eşikleriyle değerlendirildi. Eşikler Poor 0,35, Standard 0,25 ve Good 0,45. V20 validation ve V21 holdout değerlendirmeleri aynı sabit model ve karar kuralıyla, birbirinden ve eğitimden ayrık müşteriler üzerinde yapıldı. Holdout 15.000 kayıt ve 1.875 müşteri içerir.

**Holdout** · Accuracy **{scores['Accuracy']:.6f}**, Macro F1 **{scores['Macro F1']:.6f}**, Weighted F1 **{scores['Weighted F1']:.6f}**, Macro OvR AUC **{scores['ROC-AUC (Multiclass Macro OvR)']:.6f}** ve Log Loss **{scores['Log Loss']:.6f}**. Log Loss ve ROC-AUC özgün model olasılıklarından hesaplandı. Komşu hata %{100 * scores['Adjacent Error Rate']:.2f}, uzak hata %{100 * scores['Far Error Rate']:.2f}. Oranların paydası tüm holdout kayıtlarıdır.

Train Macro F1 {summary.at['Macro F1', 'Train']:.6f}, V20 validation Macro F1 {summary.at['Macro F1', 'Validation']:.6f}. Train skorları in-sample’dır. Train − Validation ve Train − Test Macro F1 farkları sırasıyla {macro['Train–Validation Gap']:+.6f} ve {macro['Train–Test Gap']:+.6f}. Accuracy farkları {accuracy['Train–Validation Gap']:+.6f} ve {accuracy['Train–Test Gap']:+.6f}.
"""
    save(OUT / "V21_Holdout_Test_Evaluation_Raporu.md", text)
    return text


def run():
    require((v20.OUT / "train_validation_comparison.csv").is_file(),
            "Önce V20’nin train–validation karşılaştırma CSV’si kaydedilmiş olmalı.")
    config, model_meta, prior, files = references()
    holdout, splits, hashes = read_splits(config, model_meta, prior)
    predictions = predict_holdout(holdout, config, model_meta)
    scores, by_class, matrix, y, p = measure(predictions)
    comparison, gaps, validation_matrix = compare_v20(scores)
    errors = matrix.loc[matrix.Distance.gt(0)].assign(Fraction_Of_All_Rows=lambda data: data.Count / len(holdout))
    require(len(errors) == 6, "Altı sınıflandırma hata yönünün tamamı raporlanmalı.")
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "holdout_predictions.parquet": predictions,
        "holdout_metrics.csv": pd.DataFrame(scores.items(), columns=["Metric", "Holdout Test"]),
        "holdout_class_metrics.csv": by_class,
        "holdout_confusion_matrices.csv": matrix,
        "holdout_error_directions.csv": errors,
        "train_validation_holdout_comparison.csv": comparison,
        "holdout_gap_summary.csv": gaps,
    }
    for filename, table in tables.items():
        save(OUT / filename, table)
    for path in (v20.OUT / "metadata.json", v20.OUT / "train_validation_comparison.csv", v20.OUT / "metrics.csv",
                 v20.OUT / "confusion_matrices.csv", v20.CLEAN_META, v20.SPLIT_META, FEATURES):
        hashes[source_key(path)] = source_sha(path)
    save(OUT / "holdout_metadata.json", dict(Model="V18", Model_Fit_Rows=70000, Feature_Count=39,
         Features=config["Features"], Thresholds=config["Thresholds"], Decision="V18 S02",
         Splits=splits, Pairwise_Overlapping_Customers=0, Pairwise_Overlapping_Source_Rows=0,
         Model_SHA256=files["final_model.json"], Preprocessing_SHA256=files["preprocessing_pipeline.joblib"],
         Inference_Config_SHA256=files["inference_config.json"], Sources_SHA256=hashes))
    text = report(scores, comparison, gaps)
    figures(matrix, validation_matrix, comparison, by_class, y, p, scores)
    return comparison, gaps, by_class, tables["holdout_metrics.csv"], text
