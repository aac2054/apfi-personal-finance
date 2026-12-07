# Dataset cards

| Dataset | Source | Size | Used by | Notes |
|---|---|---|---|---|
| mitulshah/transaction-categorization | https://huggingface.co/datasets/mitulshah/transaction-categorization | 4,501,043 rows; description, category (10), country (5), currency | Ingestion categoriser (train/val/test) | Gated, access granted 28 Nov 2026. MIT licence. 69% exact duplicates removed before splitting. |
| DoDataThings/us-bank-transaction-categories | https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories | 16,000 rows; 16 labels | External test + adaptation (30/70 split) | 11 labels mapped to ours (8,580 rows); Subscription, Travel, Housing, Education, Personal Care dropped as ambiguous. |
| Synthetic user ledger | `scripts/make_synthetic.py` | 2,054 rows, Dec 2024–Nov 2026 | Dedup, anomaly, forecasting, merchant memory, use case | London MSc student persona, GBP. Labelled: true_category, is_duplicate (39), is_anomaly (61). `demo_statement_nov2026.csv` = what a user uploads. |

Not used: Kaggle "Personal Budget Transactions" (needs a Kaggle sign-in; the synthetic ledger covers forecasting with ground truth).

`data/raw/` holds the downloaded Parquet files (not committed). `data/processed/` holds the clean splits and `data_stats.json`.
