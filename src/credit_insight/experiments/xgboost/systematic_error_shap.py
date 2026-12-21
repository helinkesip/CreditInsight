"""V11 analysis of saved V09 out-of-fold decisions."""
import ast
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax
from scipy.stats import rankdata

from ._layout import MODULE_DIR, NOTEBOOK_DIR, ROOT, source_key, source_sha
HIST = ROOT / "outputs/CreditScore_Models/XGBoost"
V09, V10, OUT = (HIST / name for name in ("V09", "V10", "V11"))
CV_ROOT = ROOT / "data/processed/cv_ready/v1"
CV_DIR = CV_ROOT / "tree_based"
CV_META = ROOT / "outputs/CreditScore_Preprocessing/13_Cross_Validation_Preparation/fold_metadata.json"
CLEAN_PATH = ROOT / "data/processed/cleaned/v1/train_cleaned.parquet"
CLEAN_METADATA = ROOT / "outputs/CreditScore_Preprocessing/10_Data_Cleaning/cleaning_results/cleaning_metadata.json"
V08_CUSTOMERS = HIST / "V08/customer_metrics.parquet"
LABELS = ["Poor", "Standard", "Good"]
TARGET = {label: i for i, label in enumerate(LABELS)}
PROB = [f"Probability_{label}" for label in LABELS]
FOLDS = [f"F{i}" for i in range(1, 6)]
GROUPS = ["Sistematik · sabit", "Sistematik · değişken", "Diğer"]
IDENTITY = ["Source_Row", "Anonymous_Customer", "Fold", "Month_Number",
            "True_Class", "Predicted_Class", "Cohort"]
FINANCIAL = [
    "Amount_invested_monthly", "Annual_Income", "Credit_History_Age",
    "Credit_Utilization_Ratio", "Debt_to_Annual_Income", "Delay_from_due_date",
    "EMI_to_Salary", "Investment_to_Salary", "Monthly_Inhand_Salary",
    "Num_Bank_Accounts", "Num_Credit_Card", "Num_Credit_Inquiries",
    "Num_of_Delayed_Payment", "Num_of_Loan", "Outstanding_Debt",
    "Total_Accounts", "Total_EMI_per_month", "Unique_Loan_Types",
]


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(content, pd.DataFrame):
        if path.suffix == ".parquet":
            content.to_parquet(temp, index=False)
        else:
            content.to_csv(temp, index=False, encoding="utf-8-sig")
    else:
        payload = json.dumps(content, indent=2, ensure_ascii=False) if path.suffix == ".json" else content
        temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def checked(path, expected, inputs):
    digest = source_sha(path)
    require(digest == expected, f"Kaynak özeti uyuşmuyor: {path.name}")
    inputs[source_key(path)] = digest
    return path


def read_reference():
    inputs = {}
    v10meta = read_json(V10 / "metadata.json")
    history = v10meta["Source_SHA256"]
    ref_path = checked(V09 / "metadata.json", history["outputs/CreditScore_Models/XGBoost/V09/metadata.json"], inputs)
    ref = read_json(ref_path)
    require(ref["Run_ID"] == v10meta["V09_Run_ID"] and ref["Fit_Count"] == 5 and
            ref["Params"]["objective"] == "multi:softprob" and ref["Params"]["n_estimators"] == 150,
            "V09 model ve V10 lineage uyuşmuyor.")
    names = ref["Features"]
    require(len(names) == len(set(names)) == 87 and sum(s.startswith("FE01_") for s in names) == 28,
            "V09 FE01 şeması geçersiz.")
    oof_path = checked(V09 / "predictions/oof.parquet",
                       history["outputs/CreditScore_Models/XGBoost/V09/predictions/oof.parquet"], inputs)
    oof = pd.read_parquet(oof_path).sort_values("Source_Row").reset_index(drop=True)
    require(len(oof) == 70000 and oof.Source_Row.is_unique and oof.Customer_ID.nunique() == 8750
            and set(oof.Fold) == set(FOLDS) and oof.Customer_ID.notna().all()
            and set(oof.True_Class) == set(oof.Predicted_Class) == set(LABELS), "V09 OOF kapsamı farklı.")
    oof["Anonymous_Customer"] = pd.factorize(oof.Customer_ID, sort=True)[0] + 1
    timeline = oof.sort_values(["Anonymous_Customer", "Month_Number"]).copy()
    by_customer = timeline.groupby("Anonymous_Customer", sort=True)
    require(by_customer.Fold.nunique().eq(1).all() and
            by_customer.Month_Number.agg(tuple).map(lambda x: x == tuple(range(1, 9))).all(),
            "OOF müşteri fold üyeliği veya ay hizalaması hatalı.")
    timeline["Changed"] = by_customer.True_Class.shift().ne(timeline.True_Class) & timeline.Month_Number.gt(1)
    timeline["Correct"] = timeline.True_Class.eq(timeline.Predicted_Class)
    customers = timeline.groupby("Anonymous_Customer").agg(
        N=("Source_Row", "size"), True_Changes=("Changed", "sum"), Correct_Months=("Correct", "sum"))
    legacy = pd.read_parquet(V08_CUSTOMERS, columns=["Anonymous_Customer", "N", "True_Changes", "Complete", "All_Wrong_Months"])
    legacy = legacy.set_index("Anonymous_Customer", verify_integrity=True).sort_index()
    require(customers.index.equals(legacy.index) and legacy.Complete.all()
            and np.array_equal(customers[["N", "True_Changes"]], legacy[["N", "True_Changes"]]),
            "V08 anonim müşteri eşlemesi veya etiket geçiş sayısı uyuşmuyor.")
    customers["Systematic"] = legacy.All_Wrong_Months.eq(8)
    stable = customers.True_Changes.eq(0)
    customers["Cohort"] = np.select([customers.Systematic & stable, customers.Systematic & ~stable],
                                     GROUPS[:2], default=GROUPS[2])
    oof = oof.join(customers[["Cohort", "Correct_Months", "True_Changes"]], on="Anonymous_Customer")
    saved = pd.read_csv(V10 / "01_systematic_cohort.csv").set_index("Label_Stability")
    subset = oof.loc[oof.Cohort.ne(GROUPS[2])]
    saved_dist = pd.read_csv(V10 / "02_systematic_class_distribution.csv")
    for title, group, number in [("Tümü", subset, 729), ("Sabit", subset.loc[subset.Cohort.eq(GROUPS[0])], 521),
                                 ("Değişken", subset.loc[subset.Cohort.eq(GROUPS[1])], 208)]:
        actual = [group.Anonymous_Customer.nunique(), len(group), int(group.True_Class.eq(group.Predicted_Class).sum())]
        require(actual[0] == number and actual == saved.loc[title, ["Customers", "Rows", "V09_Corrected"]].tolist(),
                f"V10 kohort sayıları uyuşmuyor: {title}")
        for kind, column in [("Gerçek", "True_Class"), ("V09 tahmini", "Predicted_Class")]:
            if title != "Tümü":
                expected = saved_dist.loc[saved_dist.Label_Stability.eq(title) & saved_dist.Type.eq(kind)]
                counts = group[column].value_counts().reindex(expected.Class)
                require(np.array_equal(counts, expected.Rows), f"V10 sınıf dağılımı uyuşmuyor: {title}/{kind}")
    for path in (V08_CUSTOMERS, V10 / "metadata.json", V10 / "01_systematic_cohort.csv",
                 V10 / "02_systematic_class_distribution.csv"):
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    return ref, oof, customers, inputs


def v09_helpers(cv, clean_metadata):
    """Load only the two V09 reconstruction helpers, without executing previous notebook cells."""
    sys.path[:0] = [str(ROOT / "src"), str(CV_ROOT), str(ROOT / "notebooks/CreditScore_Preprocessing"), str(ROOT)]
    from credit_insight.preprocessing.outlier_treatment import THRESHOLDS
    from credit_score_imputation import reliable_frame
    from credit_score_features import feature_frame
    from .temporal_credit_features import SOURCES, make_history

    notebook = NOTEBOOK_DIR / "09_XGBoost_Updated_Preprocessing.ipynb"
    wanted = {"fold_pipeline", "rebuild_panel"}
    helpers = {}
    for cell in read_json(notebook)["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    require(node.name not in helpers, "V09 yardımcı fonksiyonu yinelenmiş.")
                    helpers[node.name] = node
    require(helpers.keys() == wanted, "V09 yeniden oluşturma fonksiyonları eksik.")
    scope = dict(globals(), cv=cv, CLEAN_META=clean_metadata, MONTHS=clean_metadata["months"],
                 COUNTERS=[*THRESHOLDS, "Total_Accounts"], THRESHOLDS=THRESHOLDS,
                 reliable_frame=reliable_frame, feature_frame=feature_frame, SOURCES=SOURCES, make_history=make_history)
    exec(compile(ast.Module(body=list(helpers.values()), type_ignores=[]), str(notebook), "exec"), scope)
    return scope["fold_pipeline"], scope["rebuild_panel"], source_sha(notebook)


def rebuild_oof(ref, oof, inputs):
    cv = read_json(checked(CV_META, ref["CV_Hashes"]["fold_metadata.json"], inputs))
    index_path = checked(CV_META.parent / cv["Index_File"], ref["CV_Hashes"]["cv_fold_indices.npz"], inputs)
    cleaned_key = next(key for key in cv["Source_Files_SHA256"] if Path(key).name == CLEAN_PATH.name)
    clean = pd.read_parquet(checked(CLEAN_PATH, cv["Source_Files_SHA256"][cleaned_key], inputs))
    clean = clean.set_index("Source_Row", drop=False, verify_integrity=True)
    metadata = read_json(CLEAN_METADATA)
    inputs[CLEAN_METADATA.relative_to(ROOT).as_posix()] = sha(CLEAN_METADATA)
    checked(MODULE_DIR / "temporal_credit_features.py", ref["Temporal_Code_SHA256"], inputs)
    fold_pipeline, rebuild_panel, notebook_digest = v09_helpers(cv, metadata)
    inputs[(NOTEBOOK_DIR / "09_XGBoost_Updated_Preprocessing.ipynb").relative_to(ROOT).as_posix()] = notebook_digest
    by_row = oof.set_index("Source_Row", drop=False)
    pieces, models = [], {}
    with np.load(index_path, allow_pickle=False) as indices:
        source_rows = indices["source_row"]
        require(len(source_rows) == len(clean) == len(oof) and set(source_rows) == set(clean.index) == set(oof.Source_Row),
                "CV, temiz eğitim paneli ve OOF kapsamı farklı.")
        for fold in FOLDS:
            print(f"{fold} · OOF özellikleri ve model kökeni doğrulanıyor", flush=True)
            folder = CV_DIR / fold
            tables = {}
            for key in ("X", "y", "groups"):
                filename = f"val_{key}.parquet"
                path = checked(folder / filename, ref["CV_Hashes"][f"{fold}/{filename}"], inputs)
                tables[key] = pd.read_parquet(path)
            x, y, grp = (tables[k] for k in ("X", "y", "groups"))
            rows = grp.Source_Row.to_numpy()
            np.testing.assert_array_equal(rows, source_rows[indices[f"{fold}_val"]])
            np.testing.assert_array_equal(rows, y.Source_Row)
            base = by_row.loc[rows]
            panel = clean.loc[rows].reset_index(drop=True)
            require(base.Fold.eq(fold).all() and len(x) == len(y) == len(grp), f"{fold} OOF ayrımı farklı.")
            for keys in (base.Customer_ID, panel.Customer_ID):
                np.testing.assert_array_equal(keys, grp.Customer_ID)
            for labels in (base.True_Class, panel.Credit_Score):
                np.testing.assert_array_equal(labels.map(TARGET), y.Credit_Score)
            np.testing.assert_array_equal(panel.Month.map(metadata["months"]), base.Month_Number)
            checked(folder / "preprocessing_pipeline.joblib", ref["Pipeline_SHA256"][fold], inputs)
            pipe, _ = fold_pipeline(fold)
            _, history, prior, *_ = rebuild_panel(pipe, panel, x)
            np.testing.assert_array_equal(history.index, rows)
            np.testing.assert_array_equal(prior.History_Count, base.History_Count)
            full = pd.concat([x.reset_index(drop=True), history.reset_index(drop=True)], axis=1)
            require(full.columns.tolist() == ref["Features"] and not np.isinf(full.to_numpy(dtype=float)).any(),
                    f"{fold} V09 özellik sırası veya değerleri farklı.")
            proof_path = V09 / f"training_logs/{fold}_completed.json"
            proof = read_json(proof_path)
            require(proof["Run_ID"] == ref["Run_ID"], f"{fold} model başka bir çalıştırmaya ait.")
            inputs[proof_path.relative_to(ROOT).as_posix()] = sha(proof_path)
            models[fold] = checked(V09 / f"models/{fold}.json", proof["Files"]["model"], inputs)
            pred = pd.read_parquet(checked(V09 / f"predictions/{fold}_val.parquet", proof["Files"]["predictions"], inputs))
            cols = ["Source_Row", "Customer_ID", "Fold", "True_Class", "Predicted_Class", *PROB]
            pd.testing.assert_frame_equal(base[cols].reset_index(drop=True), pred[cols], check_exact=True)
            pieces.append(full.set_axis(rows))
    matrix = pd.concat(pieces, verify_integrity=True).loc[oof.Source_Row]
    return matrix, models


def class_comparisons(oof, matrix):
    features = FINANCIAL + [name for name in matrix if name.startswith("FE01_")]
    measures = oof[IDENTITY + ["Correct_Months", "True_Changes"]].join(matrix[features], on="Source_Row")
    controls = measures.loc[measures.Cohort.eq(GROUPS[2]) & measures.True_Changes.eq(0)
                            & measures.Correct_Months.ge(7)]
    records = []
    for label in LABELS:
        control = controls.loc[controls.True_Class.eq(label)].groupby("Anonymous_Customer")[features].median()
        same = measures.loc[measures.True_Class.eq(label)]
        for cohort in GROUPS[:2]:
            group = same.loc[same.Cohort.eq(cohort)].groupby("Anonymous_Customer")[features].median()
            for feature in features:
                a, b = (frame[feature].dropna().to_numpy() for frame in (group, control))
                effect = np.nan
                if len(a) and len(b):
                    ranks = rankdata(np.r_[a, b], method="average")
                    u = ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2
                    effect = 2 * u / (len(a) * len(b)) - 1
                records.append(dict(True_Class=label, Cohort=cohort, Feature=feature,
                                    Family="FE01" if feature.startswith("FE01_") else "Finansal",
                                    Systematic_Customers=len(group), Control_Customers=len(control),
                                    Systematic_n=len(a), Control_n=len(b),
                                    Systematic_Median=np.median(a) if len(a) else np.nan,
                                    Control_Median=np.median(b) if len(b) else np.nan,
                                    Rank_Biserial=effect, Abs_Effect=abs(effect)))
    return pd.DataFrame(records).sort_values(["True_Class", "Cohort", "Abs_Effect", "Feature"],
                                             ascending=[True, False, False, True])


def sample_rows(oof, seed, cap):
    rng = np.random.default_rng(seed)
    samples, counts = [], []
    oof = oof.sort_values("Source_Row")
    strata = ["Fold", "Cohort", "True_Class", "Predicted_Class"]
    for key, block in oof.groupby(strata, sort=True):
        ordered = block.iloc[rng.permutation(len(block))]
        chosen = ordered.drop_duplicates("Anonymous_Customer").head(cap)
        samples.append(chosen[IDENTITY])
        counts.append(dict(zip(strata, key), Population_Rows=len(block),
                           Population_Customers=block.Anonymous_Customer.nunique(),
                           Sample_Rows=len(chosen), Sample_Customers=chosen.Anonymous_Customer.nunique()))
    return pd.concat(samples).sort_values("Source_Row").reset_index(drop=True), pd.DataFrame(counts)


def explain(samples, oof, matrix, models, inputs, ref, seed, cap):
    cache = OUT / "shap_margin_contributions.parquet"
    manifest = OUT / "shap_cache.json"
    features = ref["Features"]
    signature = dict(Run_ID=ref["Run_ID"], Seed=seed, Cap=cap, XGBoost=xgb.__version__,
                     Code_SHA256=source_sha(Path(__file__)), Features=features, Inputs=inputs,
                     Sample_SHA256=hashlib.sha256(samples.to_csv(index=False).encode("utf-8")).hexdigest())
    if cache.is_file() and manifest.is_file():
        stored = read_json(manifest)
        if stored.get("Signature") == signature and stored.get("SHA256") == sha(cache):
            result = pd.read_parquet(cache)
            pd.testing.assert_frame_equal(result[IDENTITY], samples[IDENTITY], check_exact=True)
            print(f"TreeSHAP önbellekten yüklendi · {len(result):,} kayıt", flush=True)
            return result, True
    expected = oof.set_index("Source_Row")
    blocks = []
    for fold, sample in samples.groupby("Fold", sort=True):
        print(f"{fold} · {len(sample)} kayıt için kesin TreeSHAP", flush=True)
        model = xgb.Booster(params={"nthread": 4, "device": "cpu"})
        model.load_model(models[fold])
        require(model.feature_names == features and model.num_boosted_rounds() == 150, f"{fold} model şeması farklı.")
        data = xgb.DMatrix(matrix.loc[sample.Source_Row], nthread=4)
        margin = model.predict(data, output_margin=True, strict_shape=True).astype("float64")
        shap = model.predict(data, pred_contribs=True, approx_contribs=False, strict_shape=True).astype("float64")
        require(shap.shape == (len(sample), 3, 88) and np.isfinite(shap).all(), f"{fold} SHAP şekli geçersiz.")
        np.testing.assert_allclose(shap.sum(axis=2), margin, rtol=1e-5, atol=2e-4)
        p = softmax(margin, axis=1)
        np.testing.assert_allclose(p, expected.loc[sample.Source_Row, PROB], rtol=1e-5, atol=2e-6)
        row = np.arange(len(sample))
        true = sample.True_Class.map(TARGET).to_numpy()
        pred = sample.Predicted_Class.map(TARGET).to_numpy()
        np.testing.assert_array_equal(p.argmax(axis=1), pred)
        correct = true == pred
        p[row, true] = -1
        runner_up = p.argmax(axis=1)
        favored = np.where(correct, true, pred)
        other = np.where(correct, runner_up, true)
        diff = shap[row, favored] - shap[row, other]
        margin_diff = margin[row, favored] - margin[row, other]
        np.testing.assert_allclose(diff.sum(axis=1), margin_diff, rtol=1e-5, atol=3e-4)
        keys = sample.assign(Compared_Class=np.asarray(LABELS)[other], Margin_Difference=margin_diff,
                             Bias_Difference=diff[:, -1])
        blocks.append(keys.join(pd.DataFrame(diff[:, :-1], index=sample.index, columns=features)))
    result = pd.concat(blocks).sort_index().reset_index(drop=True)
    save(cache, result)
    save(manifest, dict(Signature=signature, SHA256=sha(cache)))
    return result, False


def summarize_shap(explanations, features):
    indexed = ["True_Class", "Predicted_Class", "Compared_Class"]
    by_direction = explanations.groupby(indexed, sort=False)
    result = []
    for keys, block in by_direction:
        for cohort in ["Tümü", *GROUPS[:2], GROUPS[2]]:
            subset = block if cohort == "Tümü" else block.loc[block.Cohort.eq(cohort)]
            if subset.empty:
                continue
            values = subset[features]
            frame = pd.DataFrame({
                "Feature": features, "Mean_Contribution": values.mean().to_numpy(),
                "Mean_Absolute_Contribution": values.abs().mean().to_numpy(),
                "Positive_Share": values.gt(0).mean().to_numpy(),
            })
            result.append(frame.assign(**dict(zip(indexed, keys)), Cohort=cohort, N=len(subset),
                                       Folds=subset.Fold.nunique(), Customers=subset.Anonymous_Customer.nunique(),
                                       Mean_Margin=subset.Margin_Difference.mean(), Mean_Bias=subset.Bias_Difference.mean()))
    table = pd.concat(result, ignore_index=True)
    table = table.sort_values([*indexed, "Cohort", "Mean_Absolute_Contribution"], ascending=[True, True, True, True, False])
    wrong = table.True_Class.ne(table.Predicted_Class)
    systematic = table.loc[wrong & table.Cohort.isin(GROUPS[:2])].copy()
    comparison = table.loc[wrong & table.Cohort.eq(GROUPS[2])]
    keys = [*indexed, "Feature"]
    systematic = systematic.merge(
        comparison[keys + ["Mean_Contribution", "Positive_Share", "N", "Customers"]].rename(
            columns={"Mean_Contribution": "Other_Mean_Contribution", "Positive_Share": "Other_Positive_Share",
                     "N": "Other_N", "Customers": "Other_Customers"}), on=keys, how="left", validate="many_to_one")
    systematic["Contribution_Difference"] = systematic.Mean_Contribution - systematic.Other_Mean_Contribution
    return table, systematic


def figures(compare, attributions, systematic):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharex=True)
    for label, ax in zip(LABELS, axes):
        top = compare.loc[compare.True_Class.eq(label) & compare.Cohort.eq(GROUPS[0])].head(6).iloc[::-1]
        ax.barh(top.Feature.str.replace("FE01_", "", regex=False), top.Rank_Biserial,
                color=np.where(top.Rank_Biserial > 0, "#ad542b", "#256b89"))
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(title=label, xlabel="Sıra-biseriyel etki", xlim=(-1, 1))
    fig.suptitle("Aynı sabit gerçek sınıfta sistematik hata ve başarılı müşteri karşılaştırması")
    finish(fig, "01_sinif_ici_etkiler.png")

    plot = attributions.loc[attributions.Cohort.eq("Tümü") & attributions.True_Class.ne(attributions.Predicted_Class)].copy()
    plot["Yön"] = plot.True_Class + " → " + plot.Predicted_Class
    top = plot.groupby("Yön").head(3).Feature.unique()
    grid = plot.pivot(index="Feature", columns="Yön", values="Mean_Contribution").loc[top]
    bound = np.abs(grid.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=24, ha="right")
    ax.set_yticks(range(len(grid)), grid.index)
    ax.set_title("Altı hata yönünde tahmin edilen sınıfı destekleyen ortalama katkılar")
    fig.colorbar(im, ax=ax, label="Tahmin − gerçek ham skoruna SHAP katkısı")
    finish(fig, "02_hata_yonleri_shap.png")

    supported = systematic.loc[systematic.Cohort.eq(GROUPS[0]) & systematic.Customers.ge(10) &
                               systematic.Other_Customers.ge(10)].copy()
    supported["Yön"] = supported.True_Class + " → " + supported.Predicted_Class
    top = supported.sort_values("Mean_Absolute_Contribution", ascending=False).groupby("Yön", sort=False).head(2)
    if not top.empty:
        fig, ax = plt.subplots(figsize=(11, max(4, len(top) * 0.32)))
        y = np.arange(len(top))
        ax.scatter(top.Mean_Contribution, y, color="#ad542b", label="Sistematik, sabit etiket")
        ax.scatter(top.Other_Mean_Contribution, y, color="#256b89", label="Aynı yönde diğer hatalar")
        ax.set_yticks(y, top["Yön"] + " · " + top.Feature)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(xlabel="Tahmin − gerçek ham skoruna ortalama SHAP katkısı",
               title="Sistematik müşteri hatalarında öne çıkan katkıların karşılaştırması")
        ax.legend()
        finish(fig, "03_sistematik_hata_shap.png")


def report(compare, sample_counts, shap_table, systematic, customers, explanations, ref, inputs, reused, seed, cap):
    best = compare.loc[compare.Cohort.eq(GROUPS[0])].groupby("True_Class", sort=False).head(3)
    class_text = []
    for label in LABELS:
        block = best.loc[best.True_Class.eq(label)]
        leading = ", ".join(f"{r.Feature} ({r.Rank_Biserial:+.2f})" for r in block.itertuples())
        class_text.append(f"- **{label}** · {block.Systematic_Customers.iloc[0]} sistematik ve "
                          f"{block.Control_Customers.iloc[0]} başarılı müşteri. En büyük etkiler {leading}.")
    wrong = shap_table.loc[shap_table.True_Class.ne(shap_table.Predicted_Class) & shap_table.Cohort.eq("Tümü")]
    direction_lines = []
    for row in wrong.groupby(["True_Class", "Predicted_Class"], sort=False).head(1).itertuples():
        direction_lines.append(f"- **{row.True_Class} → {row.Predicted_Class}** · "
                               f"{row.Feature} ({row.Mean_Contribution:+.3f} ortalama katkı, {row.Customers} müşteri).")
    supported = systematic.loc[systematic.Cohort.eq(GROUPS[0]) & systematic.Customers.ge(10) &
                               systematic.Other_Customers.ge(10) & systematic.Mean_Contribution.gt(0)]
    recurring = (supported.loc[supported.Positive_Share.ge(.5)].groupby("Feature")
                 .agg(Directions=("Predicted_Class", "size"), Mean_Absolute=("Mean_Absolute_Contribution", "mean"))
                 .sort_values(["Directions", "Mean_Absolute"], ascending=False))
    repeated = recurring.loc[recurring.Directions.ge(2)].head(3)
    patterns = ", ".join(f"{feature} ({int(row.Directions)} yön)" for feature, row in repeated.iterrows())
    pattern_line = (f"Birden fazla hata yönünde sistematik müşterilerin çoğunda tahmin lehine katkı veren özellikler {patterns}."
                    if patterns else "Belirlenen destek ve işaret eşiğinde birden fazla yönde tekrarlanan özellik görülmedi.")
    correct = shap_table.loc[shap_table.True_Class.eq(shap_table.Predicted_Class) & shap_table.Cohort.eq("Tümü")]
    correct_lines = []
    for label in LABELS:
        row = correct.loc[correct.True_Class.eq(label)].sort_values("Mean_Absolute_Contribution", ascending=False).iloc[0]
        correct_lines.append(f"- **{label}** · {row.Feature} ({row.Mean_Contribution:+.3f}; "
                             f"ikinci sınıf {row.Compared_Class}, {row.Customers} müşteri).")
    n = len(explanations)
    nc = explanations.Anonymous_Customer.nunique()
    cohort_n = explanations.groupby("Cohort").agg(Rows=("Source_Row", "size"), Customers=("Anonymous_Customer", "nunique"))
    sizes = ", ".join(f"{g} {r.Rows} kayıt/{r.Customers} müşteri" for g, r in cohort_n.iterrows())
    body = f"""# V11 · Sistematik müşteri hataları ve SHAP

V09 Multiclass XGBoost + FE01 (87 özellik) açıklandı. V08’de altı V07 stratejisinin sekiz ay boyunca ortak hataya düştüğü 729 müşterinin (521 sabit, 208 değişken etiketli) kimliği V09 ile eşleştirildi. V10’un kayıtlı sayıları ve sınıf dağılımları doğrulandı. V09 bu kohortta 5.832 aydan ikisini doğru tahmin etti.

## Sınıf içi farklar

Başarılı kontrol grubu aynı sabit gerçek sınıfta, V08 ortak hata kohortu dışında ve V09’da sekiz aydan en az yedisinde doğru tahmin edilen müşterilerden oluşur. Ay değerleri önce müşteri medyanına indirgenir. Sıra-biseriyel etki −1 ile +1 arasındadır. Pozitif değer sistematik grupta daha yüksek müşteri değerlerine işaret eder. FE01’de eksik müşteri özetleri geçerli örneklem sayısından çıkarılır.

Aşağıdaki özet sabit etiketli grubu gösterir. CSV’de değişken etiketli 208 müşteri için aynı sınıfta gözlenen aylara göre ayrı medyanlar yer alır. Bu müşteriler birden fazla gerçek sınıfta katkıda bulunabilir.

{chr(10).join(class_text)}

## Ham karar skoruna SHAP katkıları

Kesin TreeSHAP ile {n} kayıt, {nc} benzersiz müşteri açıklandı. {sizes}. Sabit rastgele tohum {seed} ile fold × kohort × gerçek sınıf × tahmin grubunda en çok {cap} müşteri ve müşteri başına bir ay seçildi. Bir müşteri farklı hata yönlerinde birden fazla kez görünebilir. Sonuçlar bu eşiklerle seçilen örneklemi betimler; hata yönlerinin genel sıklığını göstermez. Her satır yalnızca kayıtlı OOF modeliyle açıklandı ve model olasılıkları saklanan V09 tahminleriyle eşleşti.

Yanlış gruplarda tahmin − gerçek ham skor farkı için ortalama mutlak katkıya göre ilk özellikler şöyledir.

{chr(10).join(direction_lines)}

Doğru gruplarda gerçek sınıf − ikinci en olası sınıf farkı kullanıldı. Her gerçek sınıf için en büyük ortalama mutlak katkının görüldüğü destekleyici karşılaştırma aşağıdadır.

{chr(10).join(correct_lines)}

{pattern_line} Bu tekrar kontrolü yalnızca sabit etiketli sistematik ve aynı yöndeki diğer hatalarda en az 10’ar örneklenmiş müşteri bulunan grupları kapsar. Katkılar modelin mevcut kararlarını açıklar. Finansal özellikler, türetilmiş oranlar ve ilişkili FE01 alanları arasında katkı paylaşılabilir; nedensel sonuç çıkarılamaz.

## Sonraki deney

V09 ayarlarını ve aynı müşteri fold’larını sabit tutarak, karar anında erişilebilir önceki ay borç, ödeme gecikmesi ve hesap sayısı değerleriyle bunların aylık farklarının katkısını ölç. Eşleştirilmiş fold Macro F1 ile birlikte sabit etiketli sistematik kohorttaki hata yönlerini ve sınıf bazlı recall’ı izle. Bu kohort önceki modellerin kayıtlı hatalarından tanımlandığı için sonuçları keşifsel CV bulgusu olarak değerlendir.
"""
    save(OUT / "V11_Systematic_Error_SHAP_Raporu.md", body)
    for name, table in {
        "class_within_customer_comparison.csv": compare,
        "shap_error_direction.csv": shap_table,
        "shap_systematic_summary.csv": systematic,
        "shap_sampling_by_stratum.csv": sample_counts,
    }.items():
        save(OUT / name, table)
    save(OUT / "metadata.json", dict(V09_Run_ID=ref["Run_ID"], OOF_Features=len(ref["Features"]), OOF_Rows=int(customers.N.sum()),
         Systematic_Customers=int(customers.Systematic.sum()), Stable_Systematic_Customers=int(customers.Cohort.eq(GROUPS[0]).sum()),
         SHAP_Rows=n, SHAP_Customers=nc, Seed=seed, Sampling_Cap=cap, SHAP_Cache_Reused=reused, Source_SHA256=inputs))
    return body
