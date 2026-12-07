"""Agent 2 — Advisor agent (trends & forecasts): trends, anomalies (Isolation Forest hybrid), forecast (Holt-Winters)."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from agents.base import AgentResult, Context
from agents.features import FIXED_PAT, anomaly_features
from agents.text import normalise

MODELS = Path(__file__).resolve().parents[1] / "models"


def is_fixed(desc: str) -> bool:
    return bool(FIXED_PAT.search(normalise(desc)))


class AdvisorAgent:
    name = "advisor"

    def __init__(self):
        b = joblib.load(MODELS / "anomaly_iforest.joblib")
        self.iforest, self.feats = b["model"], b["features"]
        self.thr, self.ratio_cut = b["threshold"], b["merchant_ratio_cut"]

    def run(self, ctx: Context, payload: dict) -> AgentResult:
        cur: pd.DataFrame = payload["transactions"].copy()
        hist: pd.DataFrame = payload.get("history", pd.DataFrame(columns=cur.columns)).copy()
        for d in (cur, hist):
            d["date"] = pd.to_datetime(d["date"])
            d["month"] = d["date"].dt.to_period("M")
        month = cur["month"].max()

        # --- anomalies on discretionary spend, judged against the user's own history
        spend = cur[(cur["amount"] < 0) & ~cur["description"].map(is_fixed)]
        hspend = hist[(hist["amount"] < 0) & ~hist["description"].map(is_fixed)]
        X = anomaly_features(spend, hspend if len(hspend) > 30 else spend)[self.feats]
        score = -self.iforest.score_samples(X)
        flag = (score > self.thr) | (X["ratio_merchant_median"] > self.ratio_cut)
        anomalies = spend[flag.values].assign(anomaly_score=np.round(score[flag.values], 3))
        anomalies["typical_for_category"] = anomalies["category"].map(
            (-hspend["amount"]).groupby(hspend["category"]).median()).round(2)

        # --- trends: this month vs average of previous 3 months, per category
        all_ = pd.concat([hist, cur])
        out = all_[all_["amount"] < 0]
        monthly = (-out["amount"]).groupby([out["month"], out["category"]]).sum().unstack(fill_value=0)
        this = monthly.loc[month] if month in monthly.index else pd.Series(dtype=float)
        prev = monthly[monthly.index < month].tail(3).mean()
        trend = pd.DataFrame({"this_month": this, "avg_prev_3m": prev}).fillna(0).round(2)
        trend["change_pct"] = ((trend["this_month"] / trend["avg_prev_3m"].replace(0, np.nan) - 1) * 100).round(1)
        trend = trend.sort_values("this_month", ascending=False)

        # --- forecast next month: Holt-Winters on typical discretionary spend + scheduled fixed bills
        # forecast TYPICAL spend: drop anomalies found this month and in the history (same detector)
        hflag = pd.Series(False, index=hspend.index)
        if len(hspend) > 30:
            Xh = anomaly_features(hspend, hspend)[self.feats]
            hflag = pd.Series((-self.iforest.score_samples(Xh) > self.thr)
                              | (Xh["ratio_merchant_median"] > self.ratio_cut).values, index=hspend.index)
        typical = pd.concat([hspend[~hflag.values], spend.drop(anomalies.index)])
        disc = typical
        fixed_all = pd.concat([hist[(hist["amount"] < 0) & hist["description"].map(is_fixed)],
                               cur[(cur["amount"] < 0) & cur["description"].map(is_fixed)]])
        typical_all = pd.concat([typical, fixed_all])[["date", "description", "amount", "category"]]
        dm = (-disc["amount"]).groupby([disc["month"], disc["category"]]).sum().unstack(fill_value=0)
        fc = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cat in dm.columns:
                s = dm[cat].astype(float)
                if len(s) >= 6:
                    v = ExponentialSmoothing(s.values, trend="add", damped_trend=True).fit().forecast(1)[0]
                else:
                    v = s.tail(3).mean()
                fc[cat] = round(float(max(v, 0)), 2)
        fixed = cur[(cur["amount"] < 0) & cur["description"].map(is_fixed)]
        bills = (-fixed["amount"]).groupby(fixed["category"]).sum().round(2).to_dict()
        income = round(float(cur.loc[cur["amount"] > 0, "amount"].sum()), 2)
        spent = round(float(-cur.loc[cur["amount"] < 0, "amount"].sum()), 2)

        return AgentResult(
            agent=self.name,
            output={"month": str(month), "income": income, "spent": spent, "net": round(income - spent, 2),
                    "trend": trend, "anomalies": anomalies, "forecast_next_month": fc,
                    "forecast_total_discretionary": round(sum(fc.values()), 2),
                    "scheduled_bills": bills, "scheduled_bills_total": round(sum(bills.values()), 2),
                    "monthly_history": monthly, "typical_transactions": typical_all},
            confidence=None,
            notes=[f"{len(anomalies)} unusual transaction(s) flagged", f"forecast for {month + 1} by Holt-Winters"],
        )
