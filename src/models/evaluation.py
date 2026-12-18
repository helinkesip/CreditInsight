"""Bütün modellerin ortak değerlendirme protokolü.

1. Hiperparametreler ve karar eşikleri yalnızca Eğitim bölümündeki çapraz
   doğrulamanın kat dışı (OOF) tahminleriyle seçilir. Ön işleme her katta
   yeniden fit edilir. Ayarlar argmax Macro-F1 ile seçilir; eşik kullanan
   deneylerde eşikler, seçilen ayarın OOF tahminlerinden sonradan bulunur.
   - split_A: tabakalı 5 kat
   - split_B: genişleyen zaman penceresi (geçmiş yıllarla eğit, sonraki yılı tahmin et)
2. Seçilen model bütün Eğitim bölümüyle yeniden eğitilir.
3. Doğrulama bölümü yalnızca seçilen tek modeli ölçmek için kullanılır.
4. Test satırları bu modülde hiç okunmaz.
"""

from __future__ import annotations

import copy
import json
import os
import warnings
from datetime import datetime
from pathlib import Path
from time import sleep

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from src import preprocessing as prep
from src.models.ordinal_threshold_optimization import optimize_thresholds

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "models" / "cv_protocol"
PROTOCOL = "train_cv_v1"
LABELS = list(prep.CLASS_LABELS)
SPLITS = ("split_A", "split_B")
NUMERIC = ("term", "cltv", "dti", "pti", "pmms")
TEMPORAL_FOLD_YEARS = (2018, 2019, 2020, 2021, 2022)
SEED = 42
N_JOBS = max(1, min(6, (os.cpu_count() or 2) - 2))


def make_folds(y, years, split):
    if split == "split_A":
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        return list(folds.split(np.zeros(len(y)), y))
    if split == "split_B":
        return [(np.flatnonzero(years < year), np.flatnonzero(years == year))
                for year in TEMPORAL_FOLD_YEARS]
    raise ValueError(f"Bilinmeyen ayrım: {split}")


def decision_scores(proba):
    """Sıralı karar skoru: P(Orta) + 2 * P(Yüksek)."""
    return proba @ np.arange(3)


def predict_labels(proba, thresholds=None):
    if thresholds is None:
        codes = proba.argmax(axis=1)
    else:
        codes = np.searchsorted(thresholds, decision_scores(proba), side="right")
    return np.array(LABELS)[codes]


def macro_f1(y, prediction):
    return float(f1_score(y, prediction, labels=LABELS, average="macro", zero_division=0))


def bootstrap_macro_f1(y, prediction, n_resamples=1000):
    rng = np.random.default_rng(SEED)
    samples = (rng.integers(0, len(y), len(y)) for _ in range(n_resamples))
    scores = [macro_f1(y[index], prediction[index]) for index in samples]
    return [float(value) for value in np.percentile(scores, (2.5, 97.5))]


def evaluate_predictions(y, proba, thresholds=None):
    prediction = predict_labels(proba, thresholds)
    report = classification_report(
        y, prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float((y == prediction).mean()),
        "macro_f1": macro_f1(y, prediction),
        "macro_f1_ci95": bootstrap_macro_f1(y, prediction),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "roc_auc_ovr": float(
            roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=LABELS)
        ),
        "log_loss": float(log_loss(y, proba, labels=LABELS)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y, prediction, labels=LABELS, weights="quadratic")
        ),
        "confusion_matrix": confusion_matrix(y, prediction, labels=LABELS).tolist(),
        "report": report,
    }


def fit_model(preprocessor, model, X, y):
    """Ön işleyici ve modelin kopyalarını fit eder; yakınsama durumunu da döndürür."""
    preprocessor, model = clone(preprocessor), copy.deepcopy(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(preprocessor.fit_transform(X), y)
    converged = getattr(model, "converged_", True)
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            converged = False
        else:
            warnings.warn(warning.message, stacklevel=2)
    if list(model.classes_) != LABELS:
        raise ValueError(f"Beklenmeyen sınıf sırası: {list(model.classes_)}")
    return preprocessor, model, bool(converged)


def _fit_fold(preprocessor, model, X, y, train, held_out):
    preprocessor, model, converged = fit_model(preprocessor, model, X.iloc[train], y[train])
    return model.predict_proba(preprocessor.transform(X.iloc[held_out])), converged


def rank_candidates(X, y, years, split, preprocessor, candidates):
    """Adayları Eğitim içi OOF argmax Macro-F1 değerine göre sıralar."""
    folds = make_folds(y, years, split)
    tasks = [(model, *fold) for _, model in candidates for fold in folds]
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        results = list(tqdm(
            joblib.Parallel(n_jobs=N_JOBS, return_as="generator")(
                joblib.delayed(_fit_fold)(preprocessor, model, X, y, train, held_out)
                for model, train, held_out in tasks
            ),
            total=len(tasks), desc=f"{split} | CV", unit="model", mininterval=10,
        ))

    y_oof = np.concatenate([y[held_out] for _, held_out in folds])
    history, ranking = [], []
    for index, (params, _) in enumerate(candidates):
        fold_results = results[index * len(folds):(index + 1) * len(folds)]
        proba = np.vstack([fold_proba for fold_proba, _ in fold_results])
        converged = all(ok for _, ok in fold_results)
        score = macro_f1(y_oof, predict_labels(proba))
        history.append({**params, "converged": converged, "cv_macro_f1": score})
        if converged:
            ranking.append((score, index, proba))
    # Kararlı sıralama: eşit puanda listedeki ilk aday kazanır.
    ranking.sort(key=lambda item: -item[0])
    return ranking, history, y_oof


def run_protocol(df, split, experiment, preprocessor, candidates, config,
                 describe=None, numeric_features=NUMERIC, tune_thresholds=False):
    """Protokolü uygular, sonucu kaydeder ve özeti döndürür."""
    subset = df.loc[df[split].isin(["Eğitim", "Doğrulama"])]
    X, *_ = prep.clean_features(subset, numeric_features=numeric_features)
    y = subset[prep.TARGET_COL].to_numpy()
    train = subset[split].eq("Eğitim").to_numpy()
    X_train, y_train = X.loc[train], y[train]

    ranking, history, y_oof = rank_candidates(
        X_train, y_train, subset[prep.YEAR_COL].to_numpy()[train],
        split, preprocessor, candidates,
    )
    for cv_score, index, oof_proba in ranking:
        params, candidate = candidates[index]
        fitted, model, converged = fit_model(preprocessor, candidate, X_train, y_train)
        if converged:
            break
    else:
        raise RuntimeError(f"{experiment}/{split}: yakınsayan model yok.")

    thresholds = None
    if tune_thresholds:
        thresholds = optimize_thresholds(decision_scores(oof_proba), y_oof)

    # Doğrulama bölümü ilk ve tek kez burada kullanılır.
    proba = model.predict_proba(fitted.transform(X.loc[~train]))
    y_val = y[~train]
    validation = evaluate_predictions(y_val, proba)
    feature_names = list(fitted.get_feature_names_out())
    summary = {
        "protocol": PROTOCOL, "experiment": experiment, "split": split, "classes": LABELS,
        **config,
        "cv_scheme": ("stratified_5_fold" if split == "split_A"
                      else f"expanding_window_{TEMPORAL_FOLD_YEARS[0]}_{TEMPORAL_FOLD_YEARS[-1]}"),
        "random_state": SEED, "best_params": params,
        "cv_macro_f1": cv_score, "tuning_history": history,
        "validation_metrics": validation,
        "test_evaluated": False,
        **(describe(model, feature_names) if describe else {}),
    }
    if tune_thresholds:
        summary.update({
            "decision_score": "P(Orta) + 2 * P(Yüksek)", "decision_thresholds": thresholds,
            "cv_macro_f1_threshold": macro_f1(y_oof, predict_labels(oof_proba, thresholds)),
            "threshold_validation_metrics": evaluate_predictions(y_val, proba, thresholds),
        })
    folder = save_run({
        "model": model, "preprocessor": fitted, "feature_names": feature_names,
        "classes": LABELS, "decision_thresholds": thresholds,
    }, summary)
    low, high = validation["macro_f1_ci95"]
    tuned = (f" | Eşikli={summary['threshold_validation_metrics']['macro_f1']:.4f}"
             if tune_thresholds else "")
    print(f"{experiment} | {split} | {params} | CV={cv_score:.4f} | "
          f"Doğrulama={validation['macro_f1']:.4f} [{low:.4f}, {high:.4f}]{tuned} | "
          f"{folder.relative_to(ROOT)}", flush=True)
    return summary


def save_run(artifact, summary):
    parent = OUTPUT_DIR / summary["experiment"] / summary["split"]
    while True:
        folder = parent / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        try:
            folder.mkdir(parents=True)
            break
        except FileExistsError:
            sleep(0.1)
    joblib.dump(artifact, folder / "model.joblib")
    (folder / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return folder
