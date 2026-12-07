"""Refit ONLY the deployed (domain-adapted) categoriser with the current scikit-learn version and verify
its scores, without re-running model selection / learning curve (those results are in categoriser_metrics.json)."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_categoriser_adaptive import make, sc  # noqa: E402

P, M, R = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
tr, te = pd.read_parquet(P / "train.parquet"), pd.read_parquet(P / "test.parquet")
ext = pd.read_parquet(P / "external_test.parquet")
adapt, hold = train_test_split(ext, train_size=0.30, stratify=ext["category"], random_state=42)
m = make().fit(pd.concat([tr["text"], adapt["text"]]), pd.concat([tr["category"], adapt["category"]]),
               clf__sample_weight=np.r_[np.ones(len(tr)), np.full(len(adapt), 5.0)])
joblib.dump(m, M / "categoriser.joblib", compress=3)
v = {"sklearn_version": sklearn.__version__, "in_domain_test": sc(te["category"], m.predict(te["text"])),
     "external_holdout": sc(hold["category"], m.predict(hold["text"]))}
metrics = json.loads((R / "categoriser_metrics.json").read_text())
metrics["deployed_refit_check"] = v
(R / "categoriser_metrics.json").write_text(json.dumps(metrics, indent=2))
print(v)
