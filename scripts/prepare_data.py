"""Stage 1: clean, deduplicate and split the categorisation data.

- Removes exact duplicate (description, category) rows (69% of the raw data) BEFORE splitting,
  so no test description is seen in training (prevents leakage).
- Drops descriptions that appear with more than one label (ambiguous).
- Stratified 70/15/15 train/validation/test split on a 300k sample (CPU budget).
- Maps the external DoDataThings dataset (16 labels) onto our 10 labels; unmappable labels are dropped.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
SEED, SAMPLE = 42, 300_000

EXTERNAL_MAP = {
    "Healthcare": "Healthcare & Medical",
    "Transportation": "Transportation",
    "Income": "Income",
    "Insurance": "Financial Services",
    "Fees": "Financial Services",
    "Transfer": "Financial Services",
    "Restaurants": "Food & Dining",
    "Groceries": "Food & Dining",
    "Utilities": "Utilities & Services",
    "Entertainment": "Entertainment & Recreation",
    "Shopping": "Shopping & Retail",
    # Dropped as ambiguous across our label set: Subscription, Travel, Housing, Education, Personal Care
}


def clean(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def main() -> None:
    raw = pd.read_parquet(RAW / "mitulshah_transactions.parquet")
    stats = {"raw_rows": len(raw)}
    raw["text"] = clean(raw["transaction_description"])
    pairs = raw.drop_duplicates(["text", "category"])
    stats["unique_text_label_pairs"] = len(pairs)
    label_counts = pairs.groupby("text")["category"].nunique()
    ambiguous = set(label_counts[label_counts > 1].index)
    stats["ambiguous_texts_dropped"] = len(ambiguous)
    data = pairs[~pairs["text"].isin(ambiguous)][["text", "category", "country"]]
    stats["clean_unique_rows"] = len(data)

    data = data.sample(n=min(SAMPLE, len(data)), random_state=SEED)
    train, rest = train_test_split(data, test_size=0.30, stratify=data["category"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["category"], random_state=SEED)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        stats[f"{name}_rows"] = len(df)

    ext = pd.read_parquet(RAW / "dodatathings_us_bank.parquet")
    stats["external_raw_rows"] = len(ext)
    ext["category"] = ext["category"].map(EXTERNAL_MAP)
    ext = ext.dropna(subset=["category"])
    ext["text"] = clean(ext["description"])
    ext = ext.drop_duplicates(["text"])[["text", "category"]]
    ext.to_parquet(OUT / "external_test.parquet", index=False)
    stats["external_mapped_rows"] = len(ext)
    stats["external_label_map"] = EXTERNAL_MAP
    stats["class_balance_train"] = train["category"].value_counts().to_dict()

    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "external_label_map"}, indent=2))


if __name__ == "__main__":
    main()
