"""Stage 3b: domain adaptation of the categoriser (the 'Adaptive' in APFI).

Problem found in Stage 3: in-domain macro-F1 0.987 but only ~0.41 on real-format bank strings.
Fix: add a small labelled slice of real-format data (simulating user corrections from the review
screen) with higher sample weight. Evaluated on the untouched 70% of the external set.
Logistic regression is used because it gives calibrated probabilities -> confidence for review.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from train_categoriser import features  # noqa: E402

P, M, R = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"


def sc(y, p):
    return {"accuracy": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}


def make():
    return Pipeline([("feats", features()), ("clf", LogisticRegression(C=8, max_iter=300, solver="saga"))])


def main():
    tr, te = pd.read_parquet(P / "train.parquet"), pd.read_parquet(P / "test.parquet")
    ext = pd.read_parquet(P / "external_test.parquet")
    adapt, ext_hold = train_test_split(ext, train_size=0.30, stratify=ext["category"], random_state=42)
    ledger = pd.read_csv(ROOT / "data" / "synthetic" / "ledger_24m.csv")
    metrics = json.loads((R / "categoriser_metrics.json").read_text())

    base = make().fit(tr["text"], tr["category"])
    w = np.r_[np.ones(len(tr)), np.full(len(adapt), 5.0)]
    X = pd.concat([tr["text"], adapt["text"]])
    y = pd.concat([tr["category"], adapt["category"]])
    adapted = make().fit(X, y, clf__sample_weight=w)

    out = {"adapt_rows": len(adapt), "external_holdout_rows": len(ext_hold), "adapt_weight": 5.0}
    for name, m in [("base_lr", base), ("adapted_lr", adapted)]:
        out[name] = {"in_domain_test": sc(te["category"], m.predict(te["text"])),
                     "external_holdout": sc(ext_hold["category"], m.predict(ext_hold["text"])),
                     "synthetic_ledger": sc(ledger["true_category"], m.predict(ledger["description"]))}
        print(name, out[name], flush=True)

    # learning curve: how many corrections are needed?
    curve = {}
    for frac in (0.0, 0.05, 0.1, 0.2, 0.3):
        if frac == 0:
            curve["0"] = out["base_lr"]["external_holdout"]["macro_f1"]
            continue
        a = adapt.sample(frac=frac / 0.30, random_state=1)
        m = make().fit(pd.concat([tr["text"], a["text"]]), pd.concat([tr["category"], a["category"]]),
                       clf__sample_weight=np.r_[np.ones(len(tr)), np.full(len(a), 5.0)])
        curve[str(len(a))] = sc(ext_hold["category"], m.predict(ext_hold["text"]))["macro_f1"]
        print("curve", len(a), curve[str(len(a))], flush=True)
    out["learning_curve_external_f1_by_corrections"] = curve

    p = adapted.predict_proba(ext_hold["text"])
    conf = p.max(axis=1)
    pred = adapted.classes_[p.argmax(axis=1)]
    ok = pred == ext_hold["category"].values
    out["confidence_analysis"] = {
        f">={t}": {"share": round(float((conf >= t).mean()), 3),
                   "accuracy": round(float(ok[conf >= t].mean()), 3) if (conf >= t).any() else None}
        for t in (0.5, 0.7, 0.9)}
    out["adapted_external_report"] = classification_report(ext_hold["category"], adapted.predict(ext_hold["text"]),
                                                            output_dict=True, zero_division=0)
    metrics["adaptive"] = out
    metrics["deployed_model"] = "adapted_lr (logistic regression, word+char TF-IDF, domain-adapted)"
    (R / "categoriser_metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(adapted, M / "categoriser.joblib", compress=3)
    print(json.dumps({k: v for k, v in out.items() if k != "adapted_external_report"}, indent=2))


if __name__ == "__main__":
    main()
