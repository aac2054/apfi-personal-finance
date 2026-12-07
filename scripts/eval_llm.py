"""Evaluate the LLM parts: (a) Orchestrator routing, (b) Budget agent advice.

(a) 40 unseen paraphrases: keyword router vs trained classifier vs local LLM (zero-shot) vs hybrid.
(b) 15 scenarios (10 synthetic users' last month + affordability + goal questions): template vs local LLM,
    measuring numeric faithfulness, grounding, fact coverage, readability and latency.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from agents import llm  # noqa: E402
from agents.analysis_features import CATS, monthly_spend  # noqa: E402
from agents.base import Context  # noqa: E402
from agents.budget import check_rewrite, faithful, llm_rewrite  # noqa: E402
from agents.orchestrator import Orchestrator, build, llm_route  # noqa: E402
from train_intent import TEST  # noqa: E402

R = ROOT / "results"


def syllables(w: str) -> int:
    w = w.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def flesch(text: str) -> float:
    """Flesch Reading Ease (higher = easier; 60-70 = plain English)."""
    sents = max(1, len(re.findall(r"[.!?]+", text)) or 1)
    ws = re.findall(r"[A-Za-z]+", text)
    if not ws:
        return 0.0
    return round(206.835 - 1.015 * len(ws) / sents - 84.6 * sum(map(syllables, ws)) / len(ws), 1)


def rule_router(t):
    t = t.lower()
    if "afford" in t or "can i spend" in t:
        return "can_i_afford"
    if "goal" in t or "save" in t:
        return "goal_status"
    if "review" in t or "month" in t or "summary" in t:
        return "review_month"
    return "record"


def eval_routing(orch):
    tx, ty = zip(*TEST)
    res, preds = {}, {}
    t0 = time.time(); preds["keyword_router"] = [rule_router(t) for t in tx]; lat = {"keyword_router": (time.time() - t0) / len(tx)}
    t0 = time.time(); preds["trained_classifier"] = [str(orch.intent.predict([t])[0]) for t in tx]; lat["trained_classifier"] = (time.time() - t0) / len(tx)
    t0 = time.time(); preds["local_llm_zero_shot"] = [llm_route(t) or "none" for t in tx]; lat["local_llm_zero_shot"] = (time.time() - t0) / len(tx)
    t0 = time.time(); hyb = [orch.classify(t) for t in tx]; lat["hybrid (agent)"] = (time.time() - t0) / len(tx)
    preds["hybrid (agent)"] = [h[0] for h in hyb]
    for k, p in preds.items():
        res[k] = {"accuracy": round(float(np.mean([a == b for a, b in zip(p, ty)])), 3),
                  "ms_per_request": round(lat[k] * 1000, 1)}
    res["hybrid_llm_calls"] = sum(h[2].startswith("local LLM") for h in hyb)
    res["test_phrases"] = len(tx)
    res["errors_hybrid"] = [(t, a, p) for t, a, p in zip(tx, ty, preds["hybrid (agent)"]) if a != p]
    return res


def scenarios():
    users = ROOT / "data" / "synthetic" / "users"
    out = []
    for u in range(20, 25):
        d = pd.read_csv(users / f"user_{u:02d}.csv")
        dt = pd.to_datetime(d["date"])
        hist = d[(dt < "2026-11-01") & (d.is_duplicate == 0)].rename(columns={"true_category": "category"})
        stmt = d[dt >= "2026-11-01"][["date", "description", "amount"]]
        m = monthly_spend(hist[hist.is_anomaly == 0]).tail(3).mean()
        limits = {c: float(round(m[c] * 1.05 / 5) * 5) for c in CATS if m[c] > 10}
        goals = [{"name": "Emergency fund", "target": 2000, "saved": 600 + 50 * u % 700, "deadline": "2027-06"}]
        hist = hist[["date", "description", "amount", "category"]]
        for q in ("Review my November spending", "Can I afford a £120 jacket?", "How is my emergency fund goal?"):
            out.append((f"user_{u:02d}", q, stmt, hist, limits, goals))
    return out


def eval_budget():
    """Per-fact LLM rewrites vs templates. Every rejected rewrite = an error the checks prevented."""
    from collections import Counter
    orch = build()
    orch.use_llm = False
    orch.agents["budget"].use_llm = False
    rows, reasons, examples = [], Counter(), []
    for uid, q, stmt, hist, limits, goals in scenarios():
        ctx = Context(user_id=uid, request=q, goals=goals, limits=limits)
        orch.handle(ctx, {"statement": stmt, "history": hist})
        facts = ctx.results["budget"].output["facts"]
        final, secs, log = llm_rewrite(facts)
        reasons.update(l["reason"].split(":")[0] for l in log)
        raw_text = " ".join(l["rewrite"] for l in log)
        for name, text, lat in [("template", facts, 0.0), ("llm_unchecked", [l["rewrite"] for l in log], secs),
                                ("llm_checked (agent)", final, secs)]:
            joined = " ".join(text)
            rows.append({"scenario": f"{uid} | {q}", "generator": name,
                         "all_numbers_supported": faithful(joined, facts)[0],
                         "sentences_failing_checks": sum(not check_rewrite(f, t)[0] for f, t in zip(facts, text)),
                         "flesch_reading_ease": flesch(joined if joined.rstrip().endswith('.') else joined + '.'),
                         "words": len(joined.split()), "seconds": lat})
        if len(examples) < 6:
            examples += [l for l in log if not l["accepted"]][:1] + [l for l in log if l["accepted"]][:1]
    df = pd.DataFrame(rows)
    summary = df.groupby("generator").agg(
        scenarios=("scenario", "count"), numeric_faithfulness=("all_numbers_supported", "mean"),
        sentences_failing_checks=("sentences_failing_checks", "mean"),
        flesch_reading_ease=("flesch_reading_ease", "mean"), words=("words", "mean"),
        seconds=("seconds", "mean")).round(3)
    total = sum(reasons.values())
    df.to_csv(R / "budget_eval_rows.csv", index=False)
    return {"summary": summary.reset_index().to_dict("records"),
            "rewrites_total": total, "rewrite_acceptance_rate": round(reasons["ok"] / total, 3),
            "rejection_reasons": dict(reasons), "examples": examples}


def main():
    assert llm.available(), "local LLM files missing in models/llm"
    orch = build()
    cache = R / "llm_routing_cache.json"
    if cache.exists():
        out = {"routing": json.loads(cache.read_text())}
    else:
        out = {"routing": eval_routing(orch)}
        cache.write_text(json.dumps(out["routing"], default=str))
    print(json.dumps(out["routing"], indent=1), flush=True)
    out["budget_advice"] = eval_budget()
    print(json.dumps({k: v for k, v in out["budget_advice"].items() if k != "examples"}, indent=1))
    (R / "llm_metrics.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
