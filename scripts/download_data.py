"""Download the Hugging Face datasets into data/raw/.

Run `huggingface-cli login` first (mitulshah/transaction-categorization is gated).
The Kaggle budget dataset is downloaded manually from Kaggle into data/raw/.
"""
from pathlib import Path

from datasets import load_dataset

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("Downloading mitulshah/transaction-categorization (large, ~4.5M rows)...")
    train = load_dataset("mitulshah/transaction-categorization", split="train")
    train.to_parquet(RAW / "mitulshah_transactions.parquet")
    print(f"  saved {len(train):,} rows")

    print("Downloading DoDataThings/us-bank-transaction-categories (external test)...")
    ext = load_dataset("DoDataThings/us-bank-transaction-categories", split="train")
    ext.to_parquet(RAW / "dodatathings_us_bank.parquet")
    print(f"  saved {len(ext):,} rows")

    print("Now download the Kaggle 'Personal Budget Transactions' CSV into data/raw/.")


if __name__ == "__main__":
    main()
