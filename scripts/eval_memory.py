"""Personalisation: global model vs global + merchant memory on the user's last 6 months.
Memory is built ONLY from months 1-18 (time-based split, no leakage)."""
import json, sys
from pathlib import Path
import joblib, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agents.ingestion import build_memory
from agents.features import merchant_key

L = pd.read_csv(ROOT / "data/synthetic/ledger_24m.csv")
L = L[L.amount < 0]
d = pd.to_datetime(L.date)
hist = L[d < "2026-06-01"].rename(columns={"true_category": "category"})
test = L[d >= "2026-06-01"]
m = joblib.load(ROOT / "models/categoriser.joblib")
glob = m.predict(test.description)
mem = build_memory(hist)
k = test.description.map(merchant_key)
pers = pd.Series(glob, index=test.index).where(~k.isin(mem.index), k.map(mem["category"]))
y = test.true_category
res = {"test_rows": len(test), "memory_merchants": len(mem), "memory_coverage": round(float(k.isin(mem.index).mean()), 3),
       "global_model": {"accuracy": round(accuracy_score(y, glob), 4), "macro_f1": round(f1_score(y, glob, average="macro"), 4)},
       "global_plus_memory": {"accuracy": round(accuracy_score(y, pers), 4), "macro_f1": round(f1_score(y, pers, average="macro"), 4)},
       "baseline_keywords": None}
sys.path.insert(0, str(ROOT))
from agents.text import keyword_categorise
kw = test.description.map(keyword_categorise).fillna("UNMATCHED")
res["baseline_keywords"] = {"accuracy": round(accuracy_score(y, kw), 4), "macro_f1": round(f1_score(y, kw, average="macro"), 4)}
(ROOT / "results/personalisation_metrics.json").write_text(json.dumps(res, indent=2)); print(res)
