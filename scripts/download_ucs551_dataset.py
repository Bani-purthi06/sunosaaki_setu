"""
Download mlexplorer008/marathi_news_classification from Hugging Face,
clean & deduplicate, balance all 3 classes equally, and save ONLY
the final balanced dataset to data/marathi_news_balanced.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import preprocess_text

DATASET_NAME = "mlexplorer008/marathi_news_classification"
OUT_PATH = Path("data/marathi_news_balanced.csv")


def main() -> None:
    print(f"Downloading {DATASET_NAME}...")
    ds = load_dataset(DATASET_NAME)
    df = pd.concat([v.to_pandas() for v in ds.values()], ignore_index=True)
    df = df.rename(columns={"headline": "text", "label": "label"})[["text", "label"]]
    print(f"Raw rows: {len(df):,} | counts: {df['label'].value_counts().to_dict()}")

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[(df["text"] != "") & (df["label"] != "")]
    df["clean_text"] = df["text"].apply(preprocess_text)
    df = df[df["clean_text"] != ""]
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    print(f"Unique clean rows: {len(df):,} | counts: {df['label'].value_counts().to_dict()}")

    min_count = int(df["label"].value_counts().min())
    balanced_df = (
        pd.concat(
            [grp.sample(n=min_count, random_state=42) for _, grp in df.groupby("label", sort=True)],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )[["text", "clean_text", "label"]]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    balanced_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved balanced dataset ({len(balanced_df):,} rows, {min_count}/class) to {OUT_PATH}")


if __name__ == "__main__":
    main()
