"""Agent 3 — Analysis: compare against the user's own limits and goals (transparent rules)."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from agents.analysis_features import limit_features, monthly_spend, risk_features
from agents.base import AgentResult, Context

MODELS = Path(__file__).resolve().parents[1] / "models"


class AnalysisAgent:
    """Goals & limits. Trained parts: limit recommender (quantile GBR) and overspend early-warning (GBC).
    The user's own limits and goals stay in charge; the models only suggest and warn."""
    name = "analysis"

    def __init__(self):
        self.lim = joblib.load(MODELS / "limit_recommender.joblib")
        self.risk = joblib.load(MODELS / "overspend_risk.joblib")

    def run(self, ctx: Context, payload: dict) -> AgentResult:
        ins = ctx.results["advisor"].output
        trend: pd.DataFrame = ins["trend"]
        ms = monthly_spend(ins["typical_transactions"])  # one-offs removed by the Advisor agent
        nxt_month = pd.Period(ins["month"], "M") + 1
        rows, alerts = [], []
        for cat, limit in ctx.limits.items():
            spent = float(trend["this_month"].get(cat, 0.0))
            used = spent / limit * 100 if limit else 0
            status = "over" if used > 100 else "warning" if used >= 85 else "ok"
            nxt = ins["forecast_next_month"].get(cat, 0.0) + ins["scheduled_bills"].get(cat, 0.0)
            hist = ms[cat] if cat in ms else pd.Series([0.0])
            lf = pd.DataFrame([limit_features(hist, nxt_month, cat)])[self.lim["features"]]
            suggested = float(self.lim["model"].predict(lf)[0])
            rf = pd.DataFrame([risk_features(0.0, 0, nxt_month.days_in_month, limit, hist, nxt_month, cat)])
            risk = float(self.risk["model"].predict_proba(rf[self.risk["features"]])[0, 1])
            rows.append({"category": cat, "limit": limit, "spent": round(spent, 2), "used_pct": round(used, 1),
                         "status": status, "forecast_next_month": round(nxt, 2),
                         "forecast_over_limit": nxt > limit, "suggested_limit": round(suggested / 5) * 5,
                         "overspend_risk_next_month": round(risk, 2)})
            if risk >= self.risk["threshold"] and status != "over":
                alerts.append({"level": "low", "category": cat,
                               "message": f"{cat}: {risk:.0%} chance of going over the £{limit:,.0f} limit in "
                                          f"{nxt_month.strftime('%B')} (trained early-warning model)."})
            if status == "over":
                alerts.append({"level": "high", "category": cat,
                               "message": f"{cat}: £{spent:,.0f} spent vs £{limit:,.0f} limit ({used:.0f}%)."})
            elif status == "warning":
                alerts.append({"level": "medium", "category": cat,
                               "message": f"{cat}: {used:.0f}% of the £{limit:,.0f} limit used."})
        for _, a in ins["anomalies"].iterrows():
            alerts.append({"level": "medium", "category": a["category"],
                           "message": f"Unusual: {a['description']} £{-a['amount']:,.2f} on {a['date'].date()}"
                                      f" (typical {a['category']} spend ≈ £{a['typical_for_category'] or 0:,.0f})."})

        net = ins["net"]
        goals = []
        for g in ctx.goals:
            remaining = max(g["target"] - g["saved"], 0)
            months_left = max((pd.Period(g["deadline"], "M") - pd.Period(ins["month"], "M")).n, 1)
            needed = remaining / months_left
            on_track = net >= needed
            goals.append({**g, "remaining": round(remaining, 2), "months_left": months_left,
                          "needed_per_month": round(needed, 2), "this_month_surplus": net, "on_track": on_track,
                          "progress_pct": round(g["saved"] / g["target"] * 100, 1)})
            if not on_track:
                alerts.append({"level": "medium", "category": "Goal",
                               "message": f"{g['name']}: needs £{needed:,.0f}/month, this month left £{net:,.0f}."})

        # safe-to-spend for the rest of next month = expected income - bills - forecast typical spend - goal saving
        exp_income = ins["income"]
        goal_saving = sum(g["needed_per_month"] for g in goals)
        safe = exp_income - ins["scheduled_bills_total"] - ins["forecast_total_discretionary"] - goal_saving
        result = {"limits": pd.DataFrame(rows), "alerts": alerts, "goals": goals,
                  "safe_to_spend_next_month": round(safe, 2),
                  "safe_to_spend_breakdown": {"expected_income": exp_income,
                                              "scheduled_bills": ins["scheduled_bills_total"],
                                              "forecast_typical_spend": ins["forecast_total_discretionary"],
                                              "goal_saving": round(goal_saving, 2)}}

        amount = payload.get("amount")
        if amount is not None:
            after = safe - amount
            result["affordability"] = {
                "amount": amount, "item": payload.get("item", "this purchase"), "safe_to_spend_before": round(safe, 2),
                "safe_to_spend_after": round(after, 2),
                "verdict": "comfortable" if after > 0.25 * max(safe, 1) else "tight" if after >= 0 else "not_affordable"}

        return AgentResult(agent=self.name, output=result, confidence=None,
                           notes=[f"{len(alerts)} alert(s)", f"safe to spend next month £{safe:,.0f}"])
