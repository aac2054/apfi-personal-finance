"""Ablation: remove one capability at a time and measure the effect (test period Jun–Nov 2026)."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.features import FIXED_PAT, find_duplicates  # noqa: E402
from agents.text import normalise  # noqa: E402

warnings.filterwarnings("ignore")
L = pd.read_csv(ROOT / "data" / "synthetic" / "ledger_24m.csv", parse_dates=["date"])
test = L[L.date >= "2026-06-01"].reset_index(drop=True)


def dedup_effect():
    flags = find_duplicates(test)
    true_dup_spend = float(-test.loc[test.is_duplicate == 1, "amount"].sum())
    true_total = float(-test.loc[(test.is_duplicate == 0) & (test.amount < 0), "amount"].sum())
    agent_total = float(-test.loc[(flags == 0) & (test.amount < 0), "amount"].sum())
    residual = agent_total - true_total  # 0 = spend total exactly right after de-duplication
    return {"overstated_spend_without_dedup_gbp": round(true_dup_spend, 2),
            "overstated_spend_with_agent_gbp": round(residual, 2), "duplicates_in_period": int(test.is_duplicate.sum())}


def forecast_effect():
    s = L[(L.is_duplicate == 0) & (L.amount < 0) & ~L.description.map(lambda d: bool(FIXED_PAT.search(normalise(d))))]
    out = {}
    for name, df in [("with_anomaly_screening", s[s.is_anomaly == 0]), ("without_anomaly_screening", s)]:
        m = (-df.amount).groupby(df.date.dt.to_period("M")).sum()
        actual_clean = (-s[s.is_anomaly == 0].amount).groupby(s[s.is_anomaly == 0].date.dt.to_period("M")).sum()
        err = []
        for i in range(len(m) - 6, len(m)):
            f = ExponentialSmoothing(m.iloc[:i].values, trend="add", damped_trend=True).fit().forecast(1)[0]
            err.append(abs(actual_clean.iloc[i] - f) / actual_clean.iloc[i])
        out[name] = {"monthly_MAPE_pct_vs_typical_spend": round(float(np.mean(err)) * 100, 1)}
    return out


def main():
    pers = json.loads((ROOT / "results" / "personalisation_metrics.json").read_text())
    res = {"categorisation_last_6_months": {"keywords_only": pers["baseline_keywords"],
                                             "trained_model_only (no memory)": pers["global_model"],
                                             "full_agent (model + memory)": pers["global_plus_memory"]},
           "deduplication": dedup_effect(), "forecasting": forecast_effect()}
    (ROOT / "results" / "ablation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
