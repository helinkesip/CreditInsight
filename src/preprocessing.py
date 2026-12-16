"""CreditInsight | NSMO v70 veri ön işleme (preprocessing) yardımcı modülü.

Bu modül, sonraki modelleme notebook'larında aynı ön işleme adımlarını
kod tekrarı olmadan ve veri sızıntısı (data leakage) oluşturmadan
çağırmak için tasarlanmıştır.

Temel fonksiyonlar:
- find_project_root(): Ham ZIP dosyasını barındıran proje kök klasörünü bulur.
- load_modeling_dataset(): Ham NSMO ZIP dosyasını ve deney ayrımlarını
  salt okunur biçimde yükleyip `nsmoid` üzerinden birleştirir.
- clean_features(): Satırdan satıra bağımsız deterministik temizlik uygular
  (`pti == -4` -> `NaN` + `pti_eksik_mi` 0/1 bayrağı; `gse == -2` korunur).
- build_preprocessor(): Doğrusal/MLP (`linear_mlp`) veya ağaç tabanlı
  (`tree`) modeller için scikit-learn `ColumnTransformer` + `Pipeline` kurar.
- compute_balanced_class_weights(): Yalnızca eğitim setinden dengeli sınıf
  ağırlıklarını hesaplar.
- prepare_experiment_data(): Seçilen deney (`split_A` veya `split_B`) için
  yalnızca Eğitim bölümünde `fit`, Doğrulama ve Test bölümlerinde `transform`
  uygular ve doğrulama kontrollerini (`assert`) çalıştırır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Proje genelinde ortak kullanılan sabitler
# ---------------------------------------------------------------------------
ZIP_NAME: str = "nsmo_v70_1324_puf_csv.zip"
RAW_DATA_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("data", "raw", "nsmo_v70_1324_puf_csv.zip"),
    ("data", "raw", "nsmo_v70_1324_puf.csv"),
    ("data", "raw", "nsmo_v70_1324_puf.csv.zip"),
    ("data", "nsmo_v70_1324_puf_csv.zip"),
)
SPLITS_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("outputs", "eda", "nsmo_experiment_splits.csv"),
    ("NSMO_deney_ayrimlari.csv",),
)
DICT_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("data", "metadata", "nsmo_full_dictionary.csv"),
    ("NSMO_tam_sutun_sozlugu.csv",),
)
SPLITS_FILENAME: str = "outputs/eda/nsmo_experiment_splits.csv"
DICT_FILENAME: str = "data/metadata/nsmo_full_dictionary.csv"

ID_COL: str = "nsmoid"
YEAR_COL: str = "open_year"
TARGET_COL: str = "skor_bandı"
CLASS_LABELS: tuple[str, ...] = ("Düşük", "Orta", "Yüksek")
SPLIT_PARTS: tuple[str, ...] = ("Eğitim", "Doğrulama", "Test")

# Varsayılan başlangıç özellik listeleri (kredi açılışında bilinen temiz alanlar)
NUMERIC_FEATURES: list[str] = [
    "term",
    "cltv",
    "dti",
    "pti",
    "pmms",
]

CATEGORICAL_FEATURES: list[str] = [
    "loan_amount_cat",
    "loan_type",
    "jumbo",
    "gse",
    "cu",
    "metro_lmi",
    "borrower_num",
    "first_mort_r",
    "cashout",
    "open_month",
]

# FHFA Appendix C belgelenmiş geçerli değer aralıkları (özel kodlar hariç)
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "term": (0, 40),
    "ltv": (2, 125),
    "cltv": (2, 125),
    "dti": (1, 100),
    "pti": (0, 100),
    "pmms": (2.10, 8.32),
    "loan_amount_cat": (1, 9),
    "loan_type": (1, 4),
    "jumbo": (1, 2),
    "gse": (1, 3),  # -2 özel kodu "Uygulanamaz / GSE Dışı" olarak ayrıca ele alınır
    "cu": (1, 2),
    "metro_lmi": (1, 3),
    "borrower_num": (1, 4),
    "first_mort_r": (1, 2),
    "cashout": (1, 2),
    "open_month": (1, 12),
}

# Belgelenmiş negatif özel kodlar ve anlamları
DOCUMENTED_SPECIAL_CODES: dict[str, dict[int, str]] = {
    "pti": {-4: "Eksik ölçüm (NaN'a çevrilir)"},
    "gse": {-2: "Uygulanamaz / GSE Dışı (anlamlı kategori olarak korunur)"},
}

ModelFamily = Literal["linear_mlp", "tree"]


def find_project_root(start_dir: str | Path | None = None) -> Path:
    """CreditInsight proje kök dizinini proje kökünden, `notebooks/` veya `src/` içinden dinamik bulur."""
    base = Path(start_dir).resolve() if start_dir is not None else Path.cwd().resolve()
    module_root = Path(__file__).resolve().parent.parent
    candidates = [
        base,
        *base.parents,
        module_root,
        base / "CreditInsight",
        base / "CreditInsigt",
        base / "CreditInsight_NSMO",
    ]
    for folder in candidates:
        if (folder / "notebooks").is_dir() and (
            (folder / "data" / "metadata" / "nsmo_full_dictionary.csv").is_file()
            or (folder / "data" / "metadata" / "nsmo_column_inventory.tsv").is_file()
        ):
            return folder.resolve()
    for folder in candidates:
        if any((folder.joinpath(*parts)).is_file() for parts in RAW_DATA_CANDIDATES):
            return folder.resolve()
    raise FileNotFoundError(
        f"Proje kökü bulunamadı. Çalışma dizinini proje kökü veya 'notebooks/' "
        f"klasörü olarak ayarlayın (başlangıç: '{base}')."
    )


def find_raw_data_path(root: str | Path | None = None) -> Path:
    """Ham NSMO v70 dosyasını (`data/raw/` öncelikli) bulur."""
    project_root = find_project_root(root)
    checked: list[Path] = []
    for parts in RAW_DATA_CANDIDATES:
        candidate = project_root.joinpath(*parts)
        checked.append(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Ham NSMO veri dosyası bulunamadı. Kontrol edilen yollar:\n"
        + "\n".join(f"  - {p}" for p in checked)
    )


def find_splits_path(root: str | Path | None = None) -> Path:
    """Deney ayrımları CSV dosyasını (`outputs/eda/` öncelikli) bulur."""
    project_root = find_project_root(root)
    checked: list[Path] = []
    for parts in SPLITS_CANDIDATES:
        candidate = project_root.joinpath(*parts)
        checked.append(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Deney ayrımları dosyası bulunamadı. Kontrol edilen yollar:\n"
        + "\n".join(f"  - {p}" for p in checked)
    )


def find_dictionary_path(root: str | Path | None = None) -> Path:
    """Tam sütun sözlüğü CSV dosyasını (`data/metadata/` öncelikli) bulur."""
    project_root = find_project_root(root)
    checked: list[Path] = []
    for parts in DICT_CANDIDATES:
        candidate = project_root.joinpath(*parts)
        checked.append(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Tam veri sözlüğü dosyası bulunamadı. Kontrol edilen yollar:\n"
        + "\n".join(f"  - {p}" for p in checked)
    )


def load_dictionary(root: str | Path | None = None) -> pd.DataFrame:
    """Tam sütun sözlüğünü alan adına göre indekslenmiş şekilde okur."""
    dict_path = find_dictionary_path(root)
    return pd.read_csv(dict_path, encoding="utf-8-sig").set_index("alan")


def load_modeling_dataset(
    root: str | Path | None = None,
    usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Ham NSMO verisini ve deney ayrımlarını salt okunur biçimde birleştirir.

    Parametreler
    ------------
    root : str | Path | None
        Proje kök dizini. Boş bırakılırsa otomatik bulunur.
    usecols : Sequence[str] | None
        Ham dosyadan yalnızca belirli sütunları yüklemek için isteğe bağlı liste.
        `nsmoid` ve `open_year` otomatik eklenir.

    Döndürür
    --------
    pd.DataFrame
        Geçerli `score_orig_r` hedefine sahip 61.897 kredinin deney ayrımları ve
        ham özellik sütunlarıyla birleştirilmiş tablosu.
    """
    raw_path = find_raw_data_path(root)
    splits_path = find_splits_path(root)

    splits = pd.read_csv(splits_path, encoding="utf-8-sig")
    if usecols is not None:
        needed = list(dict.fromkeys([ID_COL, YEAR_COL, *usecols]))
        raw = pd.read_csv(raw_path, compression="infer", usecols=needed)
    else:
        raw = pd.read_csv(raw_path, compression="infer")

    merged = splits.merge(
        raw,
        on=[ID_COL, YEAR_COL],
        how="left",
        validate="one_to_one",
    )
    assert len(merged) == len(splits), "Birleştirme sonrası satır sayısı değişti."
    assert merged[ID_COL].is_unique, "Birleştirme sonrası benzersiz ID bozuldu."
    return merged


def clean_features(
    df: pd.DataFrame,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    add_pti_missing_flag: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Satırdan satıra deterministik özellik temizliği uygular (veri sızıntısı üretmez).

    Yapılan işlemler:
    1. Yalnızca seçilen sayısal ve kategorik sütunların kopyası alınır; ham tablo değiştirilmez.
    2. `pti` seçili özellikler arasındaysa:
       - `add_pti_missing_flag=True` ise `pti_eksik_mi` (0/1) bayrak sütunu oluşturulur.
       - `pti == -4` özel kodları gerçek eksik değer (`np.nan`) olarak işaretlenir.
    3. `gse == -2` değeri eksik kabul edilmez; "Uygulanamaz / GSE Dışı" anlamlı
       kategorisi olarak aynen korunur.

    Döndürür
    --------
    tuple[pd.DataFrame, list[str], list[str], list[str]]
        `(X_clean, num_cols, binary_flag_cols, cat_cols)` dörtlüsü.
    """
    num_cols = list(numeric_features)
    cat_cols = list(categorical_features)
    missing_cols = [c for c in (*num_cols, *cat_cols) if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Veri çerçevesinde bulunmayan özellik sütunları: {missing_cols}")

    X = df[num_cols + cat_cols].copy()
    binary_flag_cols: list[str] = []

    if "pti" in num_cols:
        pti_missing_mask = X["pti"].eq(-4)
        if add_pti_missing_flag:
            X["pti_eksik_mi"] = pti_missing_mask.astype("int8")
            binary_flag_cols.append("pti_eksik_mi")
        X["pti"] = X["pti"].astype("float64")
        X.loc[pti_missing_mask, "pti"] = np.nan

    # Tüm sayısal sütunların float64 olması imputer/scaler tutarlılığını garanti eder
    for col in num_cols:
        X[col] = X[col].astype("float64")

    return X, num_cols, binary_flag_cols, cat_cols


def build_preprocessor(
    model_family: ModelFamily = "linear_mlp",
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    binary_features: Sequence[str] = ("pti_eksik_mi",),
    use_polynomial_features: bool = False,
) -> ColumnTransformer:
    """Seçilen model ailesi için scikit-learn `ColumnTransformer` ön işleyicisi kurar.

    Parametreler
    ------------
    model_family : {"linear_mlp", "tree"}
        - `"linear_mlp"`: Sayısallarda medyan doldurma + `StandardScaler()`,
          kategoriklerde en sık değer doldurma + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
        - `"tree"`: Ağaç tabanlı modeller (Random Forest, XGBoost vb.) için
          ölçeklemesiz versiyon (yalnızca medyan doldurma + OHE).
    numeric_features : Sequence[str]
        Sürekli/sayısal özellik adları.
    categorical_features : Sequence[str]
        Kategorik özellik adları (`gse = -2` dahil tüm kategoriler OHE ile kodlanır).
    binary_features : Sequence[str]
        0/1 ikili bayrak sütunları (ör. `pti_eksik_mi`). Ölçeklenmeden 0/1 korunur.
    """
    if model_family not in ("linear_mlp", "tree"):
        raise ValueError(
            f"Geçersiz model_family='{model_family}'. 'linear_mlp' veya 'tree' olmalıdır."
        )

    num_cols = list(numeric_features)
    cat_cols = list(categorical_features)
    bin_cols = list(binary_features)

    if model_family == "linear_mlp":
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if use_polynomial_features:
            steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
        steps.append(("scaler", StandardScaler()))
        num_pipeline = Pipeline(steps)
    else:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if bin_cols:
        flag_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0))]
        )
        transformers.append(("flag", flag_pipeline, bin_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipeline, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def compute_balanced_class_weights(
    y_train: pd.Series | np.ndarray,
    classes: Sequence[str] = CLASS_LABELS,
) -> dict[str, float]:
    """Yalnızca eğitim hedefleri üzerinden `compute_class_weight('balanced')` hesaplar."""
    class_array = np.array(list(classes), dtype=object)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=class_array,
        y=np.asarray(y_train, dtype=object),
    )
    return {str(cls): float(w) for cls, w in zip(classes, weights)}


def prepare_experiment_data(
    df: pd.DataFrame,
    split_col: Literal["split_A", "split_B"],
    model_family: ModelFamily = "linear_mlp",
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    add_pti_missing_flag: bool = True,
    target_col: str = TARGET_COL,
    return_dataframe: bool = False,
    use_polynomial_features: bool = False,
) -> dict[str, Any]:
    """Bir deney ayrımı için veri sızıntısız ön işleme uygular ve tüm çıktıları döndürür.

    `preprocessor.fit()` çağrısı YALNIZCA `Eğitim` bölümü üzerinde yapılır;
    `Doğrulama` ve `Test` bölümlerine yalnızca `.transform()` uygulanır.
    """
    if split_col not in df.columns:
        raise KeyError(f"'{split_col}' sütunu veri çerçevesinde bulunamadı.")

    X_clean, num_cols, bin_cols, cat_cols = clean_features(
        df=df,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        add_pti_missing_flag=add_pti_missing_flag,
    )

    train_mask = df[split_col].eq("Eğitim")
    val_mask = df[split_col].eq("Doğrulama")
    test_mask = df[split_col].eq("Test")

    assert (train_mask.sum() + val_mask.sum() + test_mask.sum()) == len(df), (
        f"{split_col} bölümleri tüm satırları kapsamıyor."
    )

    X_train_raw = X_clean.loc[train_mask]
    X_val_raw = X_clean.loc[val_mask]
    X_test_raw = X_clean.loc[test_mask]

    y_train = df.loc[train_mask, target_col].copy()
    y_val = df.loc[val_mask, target_col].copy()
    y_test = df.loc[test_mask, target_col].copy()

    preprocessor = build_preprocessor(
        model_family=model_family,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        binary_features=bin_cols,
        use_polynomial_features=use_polynomial_features,
    )

    X_train_arr = preprocessor.fit_transform(X_train_raw)
    X_val_arr = preprocessor.transform(X_val_raw)
    X_test_arr = preprocessor.transform(X_test_raw)

    feature_names = list(preprocessor.get_feature_names_out())

    # Katı doğrulama kontrolleri (assert)
    assert X_train_arr.shape == (len(X_train_raw), len(feature_names))
    assert X_val_arr.shape == (len(X_val_raw), len(feature_names))
    assert X_test_arr.shape == (len(X_test_raw), len(feature_names))
    assert not np.isnan(X_train_arr).any(), "X_train içinde NaN kaldı!"
    assert not np.isnan(X_val_arr).any(), "X_val içinde NaN kaldı!"
    assert not np.isnan(X_test_arr).any(), "X_test içinde NaN kaldı!"
    assert np.isfinite(X_train_arr).all(), "X_train içinde sonsuz değer var!"
    assert np.isfinite(X_val_arr).all(), "X_val içinde sonsuz değer var!"
    assert np.isfinite(X_test_arr).all(), "X_test içinde sonsuz değer var!"

    if return_dataframe:
        X_train_out: Any = pd.DataFrame(
            X_train_arr, columns=feature_names, index=X_train_raw.index
        )
        X_val_out: Any = pd.DataFrame(
            X_val_arr, columns=feature_names, index=X_val_raw.index
        )
        X_test_out: Any = pd.DataFrame(
            X_test_arr, columns=feature_names, index=X_test_raw.index
        )
    else:
        X_train_out, X_val_out, X_test_out = X_train_arr, X_val_arr, X_test_arr

    class_weights = compute_balanced_class_weights(y_train)

    # Eğitim setinden öğrenilen medyan ve ölçekleme parametrelerini kaydet
    learned_params: dict[str, Any] = {}
    if num_cols:
        num_pipe = preprocessor.named_transformers_["num"]
        medians = num_pipe.named_steps["imputer"].statistics_
        learned_params["numeric_medians"] = {
            col: float(val) for col, val in zip(num_cols, medians)
        }
        if model_family == "linear_mlp":
            scaler = num_pipe.named_steps["scaler"]
            scaled_names = num_pipe.get_feature_names_out(num_cols)
            learned_params["numeric_means"] = {
                col: float(val) for col, val in zip(scaled_names, scaler.mean_)
            }
            learned_params["numeric_stds"] = {
                col: float(val) for col, val in zip(scaled_names, scaler.scale_)
            }

    return {
        "split_col": split_col,
        "model_family": model_family,
        "X_train": X_train_out,
        "X_val": X_val_out,
        "X_test": X_test_out,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_raw": X_train_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw,
        "feature_names": feature_names,
        "numeric_features": num_cols,
        "binary_features": bin_cols,
        "categorical_features": cat_cols,
        "preprocessor": preprocessor,
        "class_weights": class_weights,
        "learned_params": learned_params,
        "indices": {
            "Eğitim": X_train_raw.index,
            "Doğrulama": X_val_raw.index,
            "Test": X_test_raw.index,
        },
    }


def save_preprocessing_summary(
    summary_dict: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Ön işleme özetini UTF-8 JSON dosyası olarak kaydeder."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(summary_dict, fh, ensure_ascii=False, indent=2)
    return target.resolve()
