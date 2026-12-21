"""Fit and export the frozen V18 strategy on the existing 70K development training panel."""
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter
import platform

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone

from . import decision_optimization as v17
from . import final_model_inference as inference
from . import nested_feature_selection as v13
from . import systematic_error_shap as v11
from .nested_feature_selection import row_digest
from .systematic_error_shap import FOLDS, LABELS, PROB, ROOT, TARGET, require, save, sha
from ._layout import MODULE_DIR, source_key, source_sha

OUT = v11.HIST / "V18"
EXPECTED = dict(max_depth=4, learning_rate=0.07, n_estimators=125, min_child_weight=20,
                reg_alpha=0.3, reg_lambda=2, subsample=0.8, colsample_bytree=0.7)


def threshold_inputs(context, selected, archives, hashes):
    path = v17.V16 / "selected/oof.parquet"
    meta_path = v17.OUT / "metadata.json"
    report_path = v17.OUT / "oof_metrics.csv"
    meta = v11.read_json(meta_path)
    require(meta["Reference"] == "V16-T017" and meta["Trial"] == 17 and meta["OOF_Rows"] == 70000
            and meta["Features"] == selected["Features"] and meta["Params"] == selected["Params"]
            and meta["Class_Order"] == LABELS and meta["Weighting"] == "W09"
            and meta["S02_Threshold_Grid"] == list(v17.THRESHOLDS),
            "V17-S02 kayıtlı karar protokolü T017 ile uyuşmuyor.")
    for file in (path, v17.V16 / "selected/hyperparameters.json"):
        v11.checked(file, meta["Sources_SHA256"][file.relative_to(ROOT).as_posix()], hashes)
    _, _, clean, months, folds, _, _, _, _ = context
    oof = pd.read_parquet(path).sort_values("Source_Row").reset_index(drop=True)
    require(len(oof) == 70000 and oof.Source_Row.is_unique and set(oof.Source_Row) == set(clean.index)
            and oof.Trial.eq(17).all(), "T017 OOF kapsamı tam olarak 70K eğitim satırı olmalı.")
    aligned = clean.loc[oof.Source_Row]
    np.testing.assert_array_equal(oof.Customer_ID, aligned.Customer_ID)
    np.testing.assert_array_equal(oof.True_Class, aligned.Credit_Score)
    np.testing.assert_array_equal(oof.Month_Number, aligned.Month.map(months))
    for fold in FOLDS:
        cols = v13.KEYS + ["Predicted_Class", *PROB]
        stored = pd.read_parquet(archives[fold])[cols].set_index("Source_Row").sort_index()
        expected = oof.loc[oof.Fold.eq(fold), cols].set_index("Source_Row").sort_index()
        pd.testing.assert_frame_equal(stored, expected, check_exact=True)
        require(set(stored.index) == set(folds[fold]["val"]), f"{fold} T017 OOF üyeliği farklı.")
    p = v17.checked_probabilities(oof)
    np.testing.assert_array_equal(p.argmax(axis=1), oof.Predicted_Class.map(TARGET))
    development = pd.read_csv(report_path).set_index("Scenario").loc[["S00", "S01", "S02"]]
    require(development.Fold.eq("OOF").all() and development.Rows.eq(70000).all(), "V17 OOF özeti farklı kapsamda.")
    np.testing.assert_allclose(v17.macro_f1(oof.True_Class.map(TARGET).to_numpy(), p.argmax(axis=1)),
                               development.loc["S00", "Macro_F1"], rtol=0, atol=1e-10)
    for file in (meta_path, report_path):
        hashes[source_key(file)] = source_sha(file)
    return oof, p, development


def fit_thresholds(oof, p):
    y = oof.True_Class.map(TARGET).to_numpy()
    base = v17.rule_predictions(p, "S00")
    best = None
    for cuts in product(v17.THRESHOLDS, repeat=len(LABELS)):
        pred = v17.rule_predictions(p, "S02", cuts)
        score = v17.macro_f1(y, pred)
        changed = int((pred != base).sum())
        key = (-round(score, 12), changed, round(sum(abs(cut - 0.45) for cut in cuts), 12), cuts)
        if best is None or key < best[0]:
            best = key, cuts, score
    _, cuts, score = best
    np.testing.assert_array_equal(inference.threshold_classes(p, cuts), v17.rule_predictions(p, "S02", cuts))
    return dict(zip(LABELS, cuts)), {"Macro_F1_Argmax": v17.macro_f1(y, base), "Macro_F1_Fitted_S02": score,
                                    "Role": "Threshold tuning on the same development OOF rows"}


def export_runtime(hashes):
    prep = ROOT / "notebooks/CreditScore_Preprocessing"
    files = {
        "final_model_inference.py": Path(inference.__file__),
        "credit_score_features.py": prep / "credit_score_features.py",
        "credit_score_imputation.py": prep / "credit_score_imputation.py",
        "temporal_credit_features.py": MODULE_DIR / "temporal_credit_features.py",
    }
    from credit_insight.preprocessing.shared_outlier_pipeline import MODULE_FILES

    files.update({name: v11.CV_ROOT / name for name in MODULE_FILES})
    exported = []
    for name, source in files.items():
        path = OUT / "runtime" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, path)
        digest = sha(path)
        require(source_sha(source) == hashes.get(source_key(source), source_sha(source))
                and digest == sha(source), f"Runtime modülünün sürümü farklı: {name}")
        exported.append(path)
    packages = {name: version(name) for name in ("joblib", "numpy", "pandas", "scikit-learn", "scipy", "xgboost")}
    requirements = "".join(f"{name}=={value}\n" for name, value in packages.items())
    path = OUT / "requirements.txt"
    save(path, requirements)
    return [*exported, path], packages


def run():
    context = v13.load_context()
    ref, _, clean, _, _, fold_pipeline, _, _, _ = context
    selected, archives, hashes = v17.reference(context)
    params, features = selected["Params"], selected["Features"]
    require({key: params[key] for key in EXPECTED} == EXPECTED and len(features) == len(set(features)) == 39,
            "Nihai model için kayıtlı T017 parametreleri veya 39 özellik farklı.")
    for path in (Path(__file__), Path(inference.__file__), Path(v17.__file__)):
        hashes[source_key(path)] = source_sha(path)
    oof, p, development = threshold_inputs(context, selected, archives, hashes)
    cuts, tuning = fit_thresholds(oof, p)

    training = clean.reset_index(drop=True)
    require(len(training) == 70000 and training.Source_Row.is_unique and training.Customer_ID.nunique() == 8750
            and training.groupby("Customer_ID").size().eq(8).all()
            and set(training.Credit_Score) == set(LABELS), "Nihai fit yalnızca kayıtlı 70K eğitim panelini kullanabilir.")
    required = [col for col in training if col not in {"Credit_Score", "ID", "Name", "SSN"}]
    panel = training[required]
    template_path = v11.CV_DIR / "F1/preprocessing_pipeline.joblib"
    v11.checked(template_path, ref["Pipeline_SHA256"]["F1"], hashes)
    template, _ = fold_pipeline("F1")
    print("V18 · 70K üzerinde preprocessing fit", flush=True)
    preprocessor = clone(template).fit_cleaned(panel)
    policy = preprocessor.outliers_.metadata()
    require(policy["Policy"] == template.outliers_.metadata()["Policy"]
            and policy["Fit_Source_SHA256"] == row_digest(panel.Source_Row),
            "Nihai uç değer fit kapsamı veya politikası değişmiş.")
    matrix = inference.build_features(preprocessor, panel, features)
    np.testing.assert_array_equal(matrix.index, panel.Source_Row)
    y = training.Credit_Score.map(TARGET).to_numpy()
    weights, counts, normalized = v13.w09(y)
    print("V18 · tek T017 modeli, 125 tur, W09", flush=True)
    model = xgb.XGBClassifier(**params)
    tick = perf_counter()
    model.fit(matrix, y, sample_weight=weights, verbose=False)
    elapsed = perf_counter() - tick
    booster = model.get_booster()
    require(booster.feature_names == features and booster.num_boosted_rounds() == params["n_estimators"]
            and np.array_equal(model.classes_, v13.CODES), "Nihai model şeması, sınıf sırası veya tur sayısı farklı.")

    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / "final_model.json"
    pipeline_path = OUT / "preprocessing_pipeline.joblib"
    config_path = OUT / "inference_config.json"
    v13.write_model(model_path, model)
    temp = pipeline_path.with_suffix(".tmp")
    joblib.dump(preprocessor, temp, compress=3)
    temp.replace(pipeline_path)

    config = dict(Features=features, Thresholds=cuts, Class_Order=LABELS, Class_Mapping=TARGET, Params=params,
                  Required_Clean_Input=required, Month_Order=preprocessor.metadata["months"])
    save(config_path, config)
    save(OUT / "feature_names.json", features)
    save(OUT / "decision_thresholds.json", dict(Method="V17-S02", Thresholds=cuts, Threshold_Grid=list(v17.THRESHOLDS),
                                               Fit_Rows=len(oof), Source="V16-T017 OOF", Tuning=tuning))
    runtime, packages = export_runtime(hashes)
    development_rows = development.reset_index()[["Scenario", "Rows", "Macro_F1", "Accuracy"]].to_dict("records")
    metadata = dict(Reference_Features="V13-S04", Reference_Model="V16-T017", Reference_Decisions="V17-S02",
                    Training_Rows=len(training), Training_Customers=int(training.Customer_ID.nunique()),
                    Training_Row_SHA256=row_digest(training.Source_Row), Class_Counts=dict(zip(LABELS, counts.tolist())),
                    W09_Class_Weights=dict(zip(LABELS, normalized.tolist())), Outlier_Policy=policy,
                    Preprocessing_Fit="70K train only", FE01_Source="Past observed reliable values", Params=params,
                    Features=features, Train_Seconds=elapsed, XGBoost_Effective_Config=json.loads(booster.save_config()),
                    V17_Development_OOF=development_rows, Threshold_Tuning=tuning, Independent_Test_Performance=False,
                    Python=platform.python_version(), Dependencies=packages, Sources_SHA256=hashes)
    save(OUT / "metadata.json", metadata)
    report = write_report(development_rows, cuts, tuning, elapsed)
    instructions = """# V18 inference

Model paketi güvenilir bir yerel kaynaktan açılmalı. requirements.txt ile bağımlılıkları kurun. Kodun çalıştığı Python sürümünü metadata.json dosyasında bulabilirsiniz.

    from pathlib import Path
    import sys

    bundle = Path("outputs/CreditScore_Models/XGBoost/V18").resolve()
    sys.path.insert(0, str(bundle / "runtime"))
    from .final_model_inference import load_bundle

    model = load_bundle(bundle)
    result = model.predict(cleaned_panel)

cleaned_panel, v1 temiz şemasında benzersiz Source_Row ve müşteri-ay kayıtları içermelidir. FE01 için ilgili müşterinin tahmin anına kadar mevcut güvenilir gözlemlerini aynı tabloda verin. Hedef sütunu modele girmez. Çıktı girdi sırasını korur ve özgün sınıf olasılıklarıyla eşik tabanlı tek sınıf tahmini döndürür. Girdi şeması, sınıf sırası ve eşikler inference_config.json dosyasındadır.
"""
    save(OUT / "INFERENCE.md", instructions)
    artifacts = [model_path, pipeline_path, config_path, *runtime, OUT / "metadata.json", OUT / "feature_names.json",
                 OUT / "decision_thresholds.json", OUT / "V18_Final_Model_Raporu.md", OUT / "INFERENCE.md"]
    save(OUT / "manifest.json", dict(Format="CreditInsight-V18-v1",
                                    Files={path.relative_to(OUT).as_posix(): sha(path) for path in artifacts}))
    return report, config


def write_report(development, cuts, tuning, seconds):
    rows = [f"| {row['Scenario']} | {row['Macro_F1']:.6f} | {row['Accuracy']:.6f} |" for row in development]
    thresholds = ", ".join(f"{label} {cuts[label]:.2f}" for label in LABELS)
    text = f"""# V18 · Nihai XGBoost modeli

Tek model mevcut 70K eğitim panelinde fit edildi. Preprocessing aynı panelde öğrenildi. FE01 geçmişte gözlenmiş güvenilir değerlerden üretildi. V13-S04’ün 39 sıralı özelliği, T017’nin parametreleri ve eğitim etiketlerinden hesaplanan W09 sınıf ağırlıkları kullanıldı. XGBoost fit süresi {seconds:.1f} saniye.

## V17 · Geliştirme OOF performansı

| Senaryo | Macro F1 | Accuracy |
| --- | ---: | ---: |
{chr(10).join(rows)}

Nihai S02 eşikleri **{thresholds}**. Tek eşik seti, kayıtlı T017 70K OOF olasılıklarında V17-S02 ızgarası ve eşitlik kurallarıyla seçildi. Aynı OOF satırlarında argmax Macro F1 {tuning['Macro_F1_Argmax']:.6f}, seçilen global eşikle {tuning['Macro_F1_Fitted_S02']:.6f}. İkinci değer eşik seçimi için kullanılan verilere ait uyum skorudur. V17 sonuçları geliştirme performansıdır. Bağımsız validation veya test performansı ölçülmedi.
"""
    save(OUT / "V18_Final_Model_Raporu.md", text)
    return text
