# Notebooks (run in Google Colab)

| Notebook | Stage | Purpose |
|---|---|---|
| 01_eda.ipynb | 1 | Load datasets, class balance, text lengths, label mapping |
| 02_baseline.ipynb | 2 | Keyword categoriser, exact dedup, fixed thresholds → baseline scores |
| 03_categoriser.ipynb | 3 | TF-IDF + logistic regression, then DistilBERT fine-tune; 70/15/15 split |
| 04_anomaly.ipynb | 3 | Isolation Forest on synthetic ledger; precision/recall |
| 05_forecast.ipynb | 3 | Prophet/SARIMA vs naive; MAE, MAPE |
| 06_evaluation.ipynb | 7 | Baseline vs system, ablation, charts for the report |
