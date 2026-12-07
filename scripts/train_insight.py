"""Stage 3: Ingestion dedup + Insight Agent models (anomaly detector, forecaster).

Time-based protocol on the synthetic 24-month ledger:
- Train on months 1–12, validate on months 13–18 (threshold/contamination tuning), test on months 19–24.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, precision_recall_fscore_support
from statsmodels.tsa.holtwinters import ExponentialSmoothing

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.features import anomaly_features, exact_duplicates, find_duplicates, FIXED_PAT  # noqa: E402
from agents.text import normalise  # noqa: E402

M, R = ROOT / "models", ROOT / "results"
L = pd.read_csv(ROOT / "data" / "synthetic" / "ledger_24m.csv", parse_dates=["date"])
L["category"] = L["true_category"]


def prf(y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(f, 3), "flagged": int(np.sum(p)),
            "actual": int(np.sum(y))}


def pair_level(flag, partner):
    """A flag is correct if the flagged row or its matched partner is the planted duplicate."""
    hit = [(L.at[i, "is_duplicate"] == 1) or (partner[i] >= 0 and L.at[partner[i], "is_duplicate"] == 1)
           for i in L.index[flag == 1]]
    tp = int(sum(hit))
    fp, actual = len(hit) - tp, int(L["is_duplicate"].sum())
    p_, r_ = tp / max(1, tp + fp), tp / actual
    return {"precision": round(p_, 3), "recall": round(r_, 3), "f1": round(2 * p_ * r_ / max(1e-9, p_ + r_), 3),
            "flagged": len(hit), "actual": actual}


def dedup_eval():
    flag, partner = find_duplicates(L, return_pairs=True)
    ex = exact_duplicates(L)
    return {"baseline_exact_match": pair_level(ex, pd.Series(-1, index=L.index)),
            "fuzzy_window_agent": pair_level(flag, partner)}


def anomaly():
    clean = L[L["is_duplicate"] == 0]
    spend = clean[(clean["amount"] < 0) & ~clean["description"].map(lambda s: bool(FIXED_PAT.search(normalise(s))))]
    t1, t2 = pd.Timestamp("2025-12-01"), pd.Timestamp("2026-06-01")
    train, val, test = spend[spend.date < t1], spend[(spend.date >= t1) & (spend.date < t2)], spend[spend.date >= t2]
    hist = train[train["is_anomaly"] == 0]  # user's "normal" profile = training months
    Xtr, Xva, Xte = (anomaly_features(d, hist) for d in (train, val, test))
    res = {"split_rows": {"train": len(train), "val": len(val), "test": len(test)}}

    best = None
    for c in (0.01, 0.02, 0.03, 0.04, 0.05):
        m = IsolationForest(n_estimators=300, contamination=c, random_state=42).fit(Xtr)
        f = prf(val["is_anomaly"], (m.predict(Xva) == -1).astype(int))
        res.setdefault("val_tuning", {})[str(c)] = f
        if best is None or f["f1"] > best[1]["f1"]:
            best = (c, f, m)
    c, _, model = best
    res["selected_contamination"] = c
    res["isolation_forest_test"] = prf(test["is_anomaly"], (model.predict(Xte) == -1).astype(int))
    sc_te = -model.score_samples(Xte)
    thr = np.quantile(-model.score_samples(Xtr), 1 - c)
    res["hybrid_iforest_or_merchant_ratio_test"] = prf(
        test["is_anomaly"], ((sc_te > thr) | (Xte["ratio_merchant_median"] > np.log1p(2.5))).astype(int))
    res["baseline_fixed_over_100_test"] = prf(test["is_anomaly"], (-test["amount"] > 100).astype(int))
    res["baseline_zscore_gt3_test"] = prf(test["is_anomaly"], (Xte["z_cat"] > 3).astype(int))
    joblib.dump({"model": model, "features": list(Xtr.columns), "threshold": float(thr),
                 "merchant_ratio_cut": float(np.log1p(2.5))}, M / "anomaly_iforest.joblib")
    return res


def weekly_series(freq="W-SUN"):
    # discretionary spend only: fixed bills (rent, DDs, council tax) are scheduled, not forecast;
    # anomalies are removed so the model learns TYPICAL spend (one-offs are reported separately)
    s = L[(L["is_duplicate"] == 0) & (L["is_anomaly"] == 0) & (L["amount"] < 0)
          & ~L["description"].map(lambda d: bool(FIXED_PAT.search(normalise(d))))].copy()
    s["spend"] = -s["amount"]
    s["week"] = s["date"].dt.to_period(freq).dt.start_time
    w = s.pivot_table(index="week", columns="category", values="spend", aggfunc="sum").fillna(0)
    return w.iloc[1:-1] if freq.startswith("W") else w  # drop partial first/last weeks


def lag_frame(w):
    rows = []
    for cat in w.columns:
        y = w[cat]
        for i in range(8, len(y)):
            rows.append({"category": cat, "week": w.index[i], "y": y.iloc[i],
                         **{f"lag{k}": y.iloc[i - k] for k in range(1, 5)},
                         "roll4": y.iloc[i - 4:i].mean(), "roll8": y.iloc[i - 8:i].mean(),
                         "lag52": y.iloc[i - 52] if i >= 52 else y.iloc[i - 4:i].mean(),
                         "month": w.index[i].month})
    df = pd.DataFrame(rows)
    return pd.concat([df, pd.get_dummies(df["category"], prefix="c", dtype=float)], axis=1)


def monthly_eval():
    """Next-month total discretionary spend, rolling one-step over the last 6 months."""
    m = weekly_series("M").sum(axis=1)
    out = {"naive": [], "mean3": [], "holt": [], "actual": []}
    for i in range(len(m) - 6, len(m)):
        h = m.iloc[:i]
        out["actual"].append(m.iloc[i])
        out["naive"].append(h.iloc[-1])
        out["mean3"].append(h.iloc[-3:].mean())
        out["holt"].append(ExponentialSmoothing(h, trend="add", damped_trend=True).fit().forecast(1).iloc[0])
    a = np.array(out.pop("actual"))
    return {k: {"MAE_gbp": round(float(np.mean(np.abs(a - np.array(v)))), 1),
                "MAPE_pct": round(float(np.mean(np.abs(a - np.array(v)) / a) * 100), 1)} for k, v in out.items()}


def forecast():
    w = weekly_series()
    H = 16  # last 16 weeks = test
    split = w.index[-H]
    F = lag_frame(w)
    feats = [c for c in F.columns if c not in ("category", "week", "y")]
    tr, te = F[F.week < split], F[F.week >= split]
    gbr = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                    random_state=42).fit(tr[feats], tr["y"])
    preds = {"naive_last_week": te["lag1"], "moving_avg_4w": te["roll4"],
             "gradient_boosting": pd.Series(gbr.predict(te[feats]), index=te.index)}
    hw = []
    for _, r in te.iterrows():
        hist = w.loc[w.index < r["week"], r["category"]]
        try:
            hw.append(ExponentialSmoothing(hist, trend="add", damped_trend=True).fit().forecast(1).iloc[0])
        except Exception:
            hw.append(hist.iloc[-4:].mean())
    preds["holt_winters"] = pd.Series(hw, index=te.index)

    res = {"test_weeks": H, "series": int(w.shape[1]), "note": "discretionary spend, anomalies removed",
           "monthly_total_holdout_6m": monthly_eval()}
    for k, p in preds.items():
        p = p.clip(lower=0)
        res[k] = {"MAE_gbp": round(mean_absolute_error(te["y"], p), 2),
                  "WAPE_pct": round(100 * np.abs(te["y"] - p).sum() / te["y"].sum(), 1)}
    joblib.dump({"model": gbr, "features": feats}, M / "forecaster_gbr.joblib")

    cat = "Food & Dining"
    sub = te[te.category == cat]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(w.index, w[cat], color="#9aa", lw=1, label="actual (history)")
    ax.plot(sub.week, sub.y, color="#1f6f5c", lw=2, label="actual (test)")
    ax.plot(sub.week, preds["gradient_boosting"][sub.index], color="#e07a2f", lw=2, ls="--", label="GBR forecast")
    ax.plot(sub.week, preds["naive_last_week"][sub.index], color="#888", lw=1, ls=":", label="naive")
    ax.set_title(f"Weekly spend forecast — {cat} (last {H} weeks held out)")
    ax.set_ylabel("£ per week")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "forecast_food.png", dpi=140)
    plt.close(fig)
    return res


def main():
    out = {"deduplication": dedup_eval(), "anomaly": anomaly(), "forecast": forecast()}
    (R / "insight_metrics.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
