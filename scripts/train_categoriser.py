"""Stage 2+3: Ingestion Agent's categoriser. Keyword baseline vs trained models.

Model selection on the VALIDATION set; final scores on the held-out TEST set and the
EXTERNAL dataset (different bank wording) to measure generalisation.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.text import keyword_categorise, normalise  # noqa: E402

P, M, R = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
M.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)


def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalise, analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=300_000)),
    ])


CANDIDATES = {
    "complement_nb": lambda: Pipeline([("tfidf", TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2),
                                                                   min_df=2)), ("clf", ComplementNB(alpha=0.3))]),
    "linear_svc": lambda: Pipeline([("feats", features()), ("clf", LinearSVC(C=0.5))]),
    "logistic_regression": lambda: Pipeline([("feats", features()),
                                             ("clf", LogisticRegression(C=8, max_iter=300, solver="saga"))]),
}


def scores(y, p):
    return {"accuracy": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}


def main() -> None:
    tr, va, te = (pd.read_parquet(P / f"{s}.parquet") for s in ("train", "val", "test"))
    ext = pd.read_parquet(P / "external_test.parquet")
    out = {"baseline": {}, "candidates": {}}

    for name, df in [("val", va), ("test", te), ("external", ext)]:
        pred = df["text"].map(keyword_categorise).fillna("UNMATCHED")
        out["baseline"][name] = scores(df["category"], pred) | {
            "unmatched_rate": round(float((pred == "UNMATCHED").mean()), 4)}
    print("baseline", out["baseline"])

    best_name, best_f1, best_model = None, -1, None
    for name, make in CANDIDATES.items():
        t0 = time.time()
        model = make().fit(tr["text"], tr["category"])
        fit_s = time.time() - t0
        vf = scores(va["category"], model.predict(va["text"]))
        out["candidates"][name] = vf | {"train_seconds": round(fit_s, 1)}
        print(name, out["candidates"][name], flush=True)
        if vf["macro_f1"] > best_f1:
            best_name, best_f1, best_model = name, vf["macro_f1"], model

    out["selected_model"] = best_name
    t0 = time.time()
    te_pred = best_model.predict(te["text"])
    out["latency_ms_per_txn"] = round((time.time() - t0) / len(te) * 1000, 4)
    out["test"] = scores(te["category"], te_pred)
    ext_pred = best_model.predict(ext["text"])
    out["external"] = scores(ext["category"], ext_pred)
    out["test_report"] = classification_report(te["category"], te_pred, output_dict=True)
    out["external_report"] = classification_report(ext["category"], ext_pred, output_dict=True, zero_division=0)

    labels = sorted(tr["category"].unique())
    for name, y, p in [("test", te["category"], te_pred), ("external", ext["category"], ext_pred)]:
        cm = confusion_matrix(y, p, labels=labels, normalize="true")
        fig, ax = plt.subplots(figsize=(9, 7.5))
        ax.imshow(cm, cmap="Greens")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Categoriser ({best_name}) — {name} set, row-normalised")
        fig.tight_layout()
        fig.savefig(R / f"confusion_{name}.png", dpi=140)
        plt.close(fig)

    joblib.dump(best_model, M / "categoriser.joblib", compress=3)
    (R / "categoriser_metrics.json").write_text(json.dumps(out, indent=2))
    print("SELECTED", best_name, "test", out["test"], "external", out["external"])


if __name__ == "__main__":
    main()
