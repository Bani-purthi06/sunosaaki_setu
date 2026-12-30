"""
Download the full Punjabi News Classification dataset (mteb/PunjabiNewsClassification)
from Hugging Face with NO row cap, save raw data, preprocess, and create stratified splits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import preprocess_text

RAW_DIR = Path("data/ucs551_raw")
PROC_DIR = Path("data/ucs551_processed")
DATASET_NAME = "mteb/PunjabiNewsClassification"


def main() -> None:
    from datasets import load_dataset

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading full dataset: {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME)
    print("Available splits:", {k: len(v) for k, v in ds.items()})

    frames = []
    for split_name, split_ds in ds.items():
        df_s = split_ds.to_pandas()
        df_s["original_split"] = split_name
        frames.append(df_s)
    raw_df = pd.concat(frames, ignore_index=True)

    raw_path = RAW_DIR / "raw_dataset.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved raw dataset ({len(raw_df)} rows, cols={list(raw_df.columns)}) to {raw_path}")

    # Detect text and label columns
    text_col = "text" if "text" in raw_df.columns else raw_df.columns[0]
    label_col = "label" if "label" in raw_df.columns else raw_df.columns[1]

    df = raw_df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}).copy()
    before_len = len(df)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["label"] != "")]
    df["clean_text"] = df["text"].apply(preprocess_text)
    df = df[df["clean_text"] != ""]
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    df["lang"] = "pa"
    print(f"Preprocessed: {before_len} -> {len(df)} unique non-empty rows")
    print("Class counts:", df["label"].value_counts().to_dict())

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
    )

    train_df.to_csv(PROC_DIR / "train.csv", index=False)
    val_df.to_csv(PROC_DIR / "validation.csv", index=False)
    test_df.to_csv(PROC_DIR / "test.csv", index=False)

    meta = {
        "source": DATASET_NAME,
        "raw_rows": int(before_len),
        "processed_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "classes": sorted(df["label"].unique().tolist()),
    }
    with open(RAW_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved splits to {PROC_DIR}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


if __name__ == "__main__":
    main()
