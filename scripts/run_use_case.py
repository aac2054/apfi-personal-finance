"""Representative use case for the report (Section 4): 'Review my November' end to end.

Saves every agent's input summary, processing and output to results/use_case_trace.json
and a readable markdown version to results/use_case_trace.md.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.base import Context  # noqa: E402
from agents.orchestrator import build  # noqa: E402


def load_demo():
    prof = json.loads((ROOT / "data" / "user_profile.json").read_text())
    ledger = pd.read_csv(ROOT / "data" / "synthetic" / "ledger_24m.csv")
    hist = ledger[(pd.to_datetime(ledger["date"]) < "2026-11-01") & (ledger["is_duplicate"] == 0)]
    hist = hist.rename(columns={"true_category": "category"})[["date", "description", "amount", "category"]]
    stmt = pd.read_csv(ROOT / "data" / "synthetic" / "demo_statement_nov2026.csv")
    return prof, hist, stmt


def summarise(v):
    if isinstance(v, pd.DataFrame):
        return {"rows": len(v), "preview": v.head(5).reset_index().astype(str).to_dict("records")}
    if isinstance(v, dict):
        return {k: summarise(x) for k, x in v.items()}
    if isinstance(v, list):
        return [summarise(x) for x in v[:8]]
    return v


def main(message="Review my November spending"):
    prof, hist, stmt = load_demo()
    orch = build()
    ctx = Context(user_id=prof["user_id"], request=message, goals=prof["goals"], limits=prof["limits"])
    orch.handle(ctx, {"statement": stmt, "history": hist})
    trace = [{**t, "output": summarise(t.get("output"))} for t in ctx.trace]
    out = ROOT / "results"
    (out / "use_case_trace.json").write_text(json.dumps(trace, indent=2, default=str))

    md = [f"# Use case trace — \"{message}\"\n"]
    for i, t in enumerate(ctx.trace):
        md.append(f"## Step {i}: {t['agent']}")
        if t["agent"] == "orchestrator":
            md.append(f"- Intent: **{t['intent']}** (confidence {t['intent_confidence']})\n- Plan: {' → '.join(t['plan'])}")
            continue
        md.append(f"- Input: {', '.join(t['input_keys'])}\n- Time: {t['elapsed_ms']} ms")
        r = ctx.results[t["agent"]]
        md += [f"- {n}" for n in r.notes]
    adv = ctx.results["budget"].output["advice"]
    md.append("\n## Advice shown to the user\n" + "\n".join(f"{i + 1}. {a}" for i, a in enumerate(adv)))
    (out / "use_case_trace.md").write_text("\n".join(md))
    print("\n".join(md))
    return ctx


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Review my November spending")
