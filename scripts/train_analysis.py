"""Train the Analysis agent: (a) limit recommender, (b) overspend early-warning classifier.

Data: 25 synthetic users × 24 months. Split BY USER: train users 00–14, validation 15–19 (model choice),
test 20–24 (never seen). This tests whether the agent generalises to new people.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.analysis_features import CATS, limit_features, monthly_spend, risk_features  # noqa: E402

U = ROOT / "data" / "synthetic" / "users"
M, R = ROOT / "models", ROOT / "results"
Q = 0.85  # suggested limit = 85th percentile of next month's spend -> stay within it ~85% of months
TRAIN, VAL, TEST = range(0, 15), range(15, 20), range(20, 25)


def load(u):
    d = pd.read_csv(U / f"user_{u:02d}.csv")
    # typical spending: duplicates and one-off anomalies removed (the Advisor agent screens these out at run time)
    d = d[(d["is_duplicate"] == 0) & (d["is_anomaly"] == 0)].rename(columns={"true_category": "category"})
    return d


def limit_rows(users):
    rows = []
    for u in users:
        m = monthly_spend(load(u))
        for i in range(6, len(m)):
            for c in CATS:
                if m[c].iloc[:i].sum() == 0:
                    continue
                rows.append({"user": u, "month": str(m.index[i]), "cat": c, "y": m[c].iloc[i],
                             **limit_features(m[c].iloc[:i], m.index[i], c)})
    return pd.DataFrame(rows)


def pinball(y, q, a=Q):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def limit_eval(df, pred):
    within = df["y"] <= pred
    return {"coverage": round(float(within.mean()), 3), "target_coverage": Q,
            "mean_slack_gbp": round(float((pred - df["y"])[within].mean()), 2),
            "mean_overshoot_gbp": round(float((df["y"] - pred)[~within].mean()), 2) if (~within).any() else 0.0,
            "pinball_loss": round(pinball(df["y"].values, np.asarray(pred)), 2)}


def train_limits():
    tr, va, te = limit_rows(TRAIN), limit_rows(VAL), limit_rows(TEST)
    feats = [c for c in tr.columns if c not in ("user", "month", "cat", "y")]
    best = None
    for depth in (2, 3, 4):
        m = GradientBoostingRegressor(loss="quantile", alpha=Q, n_estimators=400, max_depth=depth,
                                      learning_rate=0.05, subsample=0.8, random_state=42).fit(tr[feats], tr["y"])
        pl = pinball(va["y"].values, m.predict(va[feats]))
        if best is None or pl < best[0]:
            best = (pl, depth, m)
    _, depth, model = best
    res = {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "selected_max_depth": depth,
           "test_unseen_users": {
               "baseline_last_month_x1.1": limit_eval(te, te["lag1"] * 1.1),
               "baseline_3m_mean_x1.1": limit_eval(te, te["mean3"] * 1.1),
               "baseline_3m_mean_plus_1sd": limit_eval(te, te["mean3"] + te["std3"]),
               "quantile_gbr (agent)": limit_eval(te, model.predict(te[feats]))}}
    joblib.dump({"model": model, "features": feats, "quantile": Q}, M / "limit_recommender.joblib")
    return res


def risk_rows(users, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in users:
        d = load(u)
        d = d[d["amount"] < 0].copy()
        d["date"] = pd.to_datetime(d["date"])
        m = monthly_spend(d)
        for i in range(6, len(m)):
            month = m.index[i]
            dim = month.days_in_month
            cur = d[d["date"].dt.to_period("M") == month]
            for c in CATS:
                hist = m[c].iloc[:i]
                if hist.tail(3).mean() < 5:
                    continue
                limit = float(hist.tail(3).mean() * rng.uniform(0.95, 1.25))  # a typical user-set limit
                total = m[c].iloc[i]
                cc = cur[cur["category"] == c]
                for day in (0, 7, 14, 21):
                    so_far = float(-cc.loc[cc["date"].dt.day <= day, "amount"].sum()) if day else 0.0
                    if so_far > limit:  # already over: no prediction needed
                        continue
                    f = risk_features(so_far, day, dim, limit, hist, month, c)
                    rows.append({"user": u, "cat": c, "day": day, "y": int(total > limit), **f})
    return pd.DataFrame(rows)


def cls_eval(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"auc": round(roc_auc_score(y, p), 3), "f1": round(f1_score(y, yhat), 3),
            "precision": round(precision_score(y, yhat, zero_division=0), 3),
            "recall": round(recall_score(y, yhat), 3), "brier": round(brier_score_loss(y, p), 3)}


def train_risk():
    tr, va, te = risk_rows(TRAIN, 1), risk_rows(VAL, 2), risk_rows(TEST, 3)
    feats = [c for c in tr.columns if c not in ("user", "cat", "day", "y")]
    cands = {"logistic_regression": LogisticRegression(max_iter=2000, C=1.0),
             "gradient_boosting": GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                             subsample=0.8, random_state=42)}
    val_auc, fitted = {}, {}
    for k, m in cands.items():
        fitted[k] = m.fit(tr[feats], tr["y"])
        val_auc[k] = round(roc_auc_score(va["y"], m.predict_proba(va[feats])[:, 1]), 3)
    sel = max(val_auc, key=val_auc.get)
    model = fitted[sel]
    # threshold chosen on validation to maximise F1
    pv = model.predict_proba(va[feats])[:, 1]
    thr = max(np.arange(0.2, 0.8, 0.05), key=lambda t: f1_score(va["y"], (pv >= t).astype(int)))
    p = model.predict_proba(te[feats])[:, 1]
    base = (te["pace_ratio"] > 1).astype(float).values  # linear projection rule
    res = {"rows": {"train": len(tr), "val": len(va), "test": len(te)},
           "positive_rate_test": round(float(te["y"].mean()), 3), "val_auc": val_auc, "selected": sel,
           "threshold": round(float(thr), 2),
           "test_unseen_users": {"baseline_linear_projection": cls_eval(te["y"], base),
                                 f"{sel} (agent)": cls_eval(te["y"], p, thr)},
           "by_checkin_day_f1": {}}
    for day in (0, 7, 14, 21):
        s = te["day"] == day
        res["by_checkin_day_f1"][str(day)] = {
            "baseline": round(f1_score(te.loc[s, "y"], base[s.values]), 3),
            "agent": round(f1_score(te.loc[s, "y"], (p[s.values] >= thr).astype(int)), 3)}
    joblib.dump({"model": model, "features": feats, "threshold": float(thr)}, M / "overspend_risk.joblib")

    days = list(res["by_checkin_day_f1"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(days, [res["by_checkin_day_f1"][d]["baseline"] for d in days], "o--", color="#888",
            label="linear projection rule")
    ax.plot(days, [res["by_checkin_day_f1"][d]["agent"] for d in days], "o-", color="#0F766E", lw=2,
            label="Analysis agent model")
    ax.set_xlabel("day of month when checked")
    ax.set_ylabel("F1 (unseen users)")
    ax.set_title("Overspend early warning")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(R / "overspend_warning_f1.png", dpi=140)
    return res


def main():
    out = {"limit_recommender": train_limits(), "overspend_risk": train_risk()}
    (R / "analysis_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
