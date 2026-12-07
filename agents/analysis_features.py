"""Features for the Analysis agent's trained models (shared by training and run time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATS = ["Food & Dining", "Transportation", "Shopping & Retail", "Entertainment & Recreation",
        "Healthcare & Medical", "Financial Services", "Charity & Donations", "Utilities & Services",
        "Government & Legal"]


def monthly_spend(tx: pd.DataFrame, cat_col: str = "category") -> pd.DataFrame:
    """Rows = month (Period), cols = category, values = £ spent (positive)."""
    t = tx[tx["amount"] < 0].copy()
    t["month"] = pd.to_datetime(t["date"]).dt.to_period("M")
    m = (-t["amount"]).groupby([t["month"], t[cat_col]]).sum().unstack(fill_value=0.0)
    for c in CATS:
        if c not in m:
            m[c] = 0.0
    full = pd.period_range(m.index.min(), m.index.max(), freq="M")
    return m[CATS].reindex(full, fill_value=0.0)


def limit_features(hist: pd.Series, target_month: pd.Period, cat: str) -> dict:
    """Features to predict next-month spend of one category from its monthly history (oldest→newest)."""
    h = hist.values.astype(float)
    last = lambda k: h[-k:] if len(h) >= k else h  # noqa: E731
    f = {"lag1": h[-1] if len(h) else 0.0, "lag2": h[-2] if len(h) > 1 else 0.0, "lag3": h[-3] if len(h) > 2 else 0.0,
         "mean3": float(np.mean(last(3))) if len(h) else 0.0, "std3": float(np.std(last(3))) if len(h) else 0.0,
         "mean6": float(np.mean(last(6))) if len(h) else 0.0, "max6": float(np.max(last(6))) if len(h) else 0.0,
         "same_month_last_year": h[-12] if len(h) >= 12 else (float(np.mean(last(3))) if len(h) else 0.0),
         "is_december": int(target_month.month == 12), "is_aug_sep": int(target_month.month in (8, 9))}
    f.update({f"c_{c}": int(c == cat) for c in CATS})
    return f


def risk_features(spent_so_far: float, day: int, days_in_month: int, limit: float, hist: pd.Series,
                  target_month: pd.Period, cat: str) -> dict:
    """Features for 'will this category end the month over its limit?' at a check-in day."""
    lf = limit_features(hist, target_month, cat)
    L = max(limit, 1.0)
    return {"used_ratio": spent_so_far / L, "month_progress": day / days_in_month,
            "pace_ratio": (spent_so_far / max(day, 1) * days_in_month / L) if day else lf["lag1"] / L,
            "lag1_ratio": lf["lag1"] / L, "mean3_ratio": lf["mean3"] / L, "std3_ratio": lf["std3"] / L,
            "max6_ratio": lf["max6"] / L, "smly_ratio": lf["same_month_last_year"] / L,
            "is_december": lf["is_december"], "is_aug_sep": lf["is_aug_sep"],
            **{k: v for k, v in lf.items() if k.startswith("c_")}}
