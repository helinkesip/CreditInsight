"""Read-only gate for the frozen CreditScore split and model inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "outputs/CreditScore_Preprocessing"
CV_META = PRE / "13_Cross_Validation_Preparation/fold_metadata.json"
CV_DIR = ROOT / "data/processed/cv_ready/v1/tree_based"
SPLITS = ROOT / "data/processed/splits/v1"
XGB = ROOT / "outputs/CreditScore_Models/XGBoost"
TEMPORAL = XGB / "V06/feature_sets"
FROZEN_ARCHIVE_HASH = "8842eadbaf00524d6f40bc16405d2bcd7ea47ba44ed7afcb1d59bd9216195709"
FROZEN_SPLITS = {
    "train": "73e8b954438b5fa013463b8f52f2b093b6a9ee061381fb9c17b91616df44a459",
    "val": "0b9ba55800345348c63e6fb76a73dafaf67471c2ebf84874f8ec8ce36cdd8392",
    "holdout": "46bfe757fd1027adf4bc6b2745f5561420bdd79e8385d4ed178716f09f843ac6",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def root_path(name):
    path = (ROOT / name.replace("\\", "/")).resolve()
    require(path.is_relative_to(ROOT), f"Çalışma alanı dışında girdi: {name}")
    return path


def verify_mapping(values, actual, label):
    require(bool(values), f"{label}: girdi özetleri eksik.")
    require(values.keys() == actual.keys(), f"{label}: girdi şeması farklı.")
    different = [name for name in values if values[name] != actual[name]]
    require(not different, f"{label}: güncel veriyle uyuşmuyor ({', '.join(different[:4])}).")


def verify_partitions(index_path):
    for split, expected in FROZEN_SPLITS.items():
        index = np.load(SPLITS / f"{split}_indices.npy", allow_pickle=False)
        require(np.issubdtype(index.dtype, np.integer) and index.ndim == 1, f"{split}: geçersiz indeks.")
        actual = hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()
        require(actual == expected, f"{split}: v1 üyeliği veya sırası değişmiş.")
    anchor = TEMPORAL / "cv_fold_indices.npz"
    require(sha(anchor) == FROZEN_ARCHIVE_HASH, "V06'daki dondurulmuş fold arşivi doğrulanamadı.")
    require(sha(index_path) == FROZEN_ARCHIVE_HASH, "Ortak fold arşivi dondurulmuş v1 arşiviyle aynı değil.")


def current_cv(cv, archive):
    clean = ROOT / "data/processed/cleaned/v1"
    cleaning = read_json(PRE / "10_Data_Cleaning/cleaning_results/cleaning_metadata.json")
    clean_hash = sha(clean / "train_cleaned.parquet")
    require(clean_hash == cleaning["parquet_sha256"]["train"], "Temiz train ve temizlik metadata'sı farklı.")
    require(sha(clean / "val_cleaned.parquet") == cleaning["parquet_sha256"]["val"],
            "Temiz validation ve temizlik metadata'sı farklı.")
    recorded = cv["Source_Files_SHA256"]
    require(bool(recorded), "CV kaynak dosya özetleri eksik.")
    for name, expected in recorded.items():
        require(sha(root_path(name)) == expected, f"Ortak CV güncel kaynağı yansıtmıyor: {name}")
    require(cv["Index_SHA256"] == sha(archive), "CV metadata'sı ortak indeks arşiviyle uyuşmuyor.")
    live = {"fold_metadata.json": sha(CV_META), "cv_fold_indices.npz": sha(archive)}
    for fold in range(1, 6):
        f = f"F{fold}"
        reference = cv["Artifacts"][f"tree_based/{f}"]["Output_SHA256"]
        files = ["feature_names.csv", *(f"{split}_{kind}.parquet"
                 for split in ("train", "val") for kind in ("X", "y", "groups"))]
        for name in files:
            actual = sha(CV_DIR / f / name)
            require(actual == reference[name], f"CV metadata özeti uyuşmuyor: {f}/{name}")
            live[f"{f}/{name}"] = actual
    return live, clean_hash


def verify_temporal(live, clean_hash):
    cached = read_json(TEMPORAL / "feature_sets_manifest.json")
    verify_mapping(cached["CV_SHA256"], live, "V06 temporal önbellek")
    require(cached["Observed_Train_SHA256"] == clean_hash,
            "V06 temporal önbellek farklı temiz eğitim dosyasına bağlı.")
    for group, files in cached["Files"].items():
        fold, split = group.split("/")
        for key, expected in files.items():
            require(sha(TEMPORAL / fold / f"{split}_{key}.parquet") == expected,
                    f"Temporal önbellek dosyası uyuşmuyor: {group}/{key}")


def verify_consumer(consumer, live, clean_hash):
    if consumer == "temporal":
        verify_temporal(live, clean_hash)
        return
    model = read_json(XGB / consumer / "metadata.json")
    if consumer in {"V01", "V02", "V03", "V04", "V05"}:
        key = "CV_SHA256" if consumer == "V03" else "Input_SHA256"
        verify_mapping(model[key], live, consumer)
        return
    verify_temporal(live, clean_hash)
    if consumer == "V06":
        require(model["FEATURE_SHA256"] == sha(TEMPORAL / "feature_sets_manifest.json"),
                "V06 modeli farklı temporal manifestle eğitilmiş.")
        verify_consumer("V05", live, clean_hash)
        require(model["Reference_Run"] == read_json(XGB / "V05/metadata.json")["Run_ID"],
                "V06 referans V05 çalışması farklı.")
        return
    verify_consumer("V06" if consumer == "V07" else "V07", live, clean_hash)
    values = model["Inputs"] if consumer == "V07" else model["Source_SHA256"]
    require(bool(values), f"{consumer}: kaynak özetleri eksik.")
    for path, expected in values.items():
        require(sha(root_path(path)) == expected, f"{consumer}: kaynak artık eşleşmiyor ({path}).")


def main():
    parser = argparse.ArgumentParser(description="CreditScore v1 veri ve sonuç uyumluluğunu kontrol eder.")
    parser.add_argument("--consumer", choices=["cv", "temporal", *[f"V{i:02}" for i in range(1, 9)]], default="cv")
    parser.add_argument("--partitions-only", action="store_true")
    args = parser.parse_args()
    try:
        cv = read_json(CV_META)
        archive = CV_META.parent / cv["Index_File"]
        verify_partitions(archive)
        if not args.partitions_only:
            live, clean_hash = current_cv(cv, archive)
            if args.consumer != "cv":
                verify_consumer(args.consumer, live, clean_hash)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(1, f"DUR: {error}\n")
    print("v1 dış ayrımı ve F1–F5 arşivi doğrulandı."
          if args.partitions_only else f"{args.consumer}: sabit v1 ayrımı ve girdi zinciri doğrulandı.")


if __name__ == "__main__":
    main()
