"""Agent 4 — Budget agent: plain-language advice grounded ONLY in the other agents' outputs.

Pipeline: evidence JSON → grounded facts (deterministic) → local LLM (Qwen2.5-0.5B-Instruct, CPU) rewrites
them as friendly advice → numeric faithfulness guard: every number in the LLM text must exist in the facts,
otherwise the template text is used. The agent never changes any data.
"""
from __future__ import annotations

import json
import os
import re

from agents import llm

from agents.base import AgentResult, Context

SYSTEM = ("You are a personal-finance decision-support assistant. Use ONLY the numbers in the evidence JSON. "
          "Give 3-5 short, specific, kind recommendations, each citing the figure it relies on. "
          "Do not invent numbers. Do not give investment or regulated financial advice. End with a one-line summary.")


def evidence(ctx: Context) -> dict:
    ins = ctx.results.get("advisor").output if "advisor" in ctx.results else {}
    ana = ctx.results.get("analysis").output if "analysis" in ctx.results else {}
    plan = next((t for t in ctx.trace if t.get("agent") == "orchestrator"), {})
    ev = {"intent": plan.get("intent", "review_month")}
    if ins:
        t = ins["trend"]
        ev |= {"month": ins["month"], "income": ins["income"], "spent": ins["spent"], "net": ins["net"],
               "top_categories": t.head(4)[["this_month", "avg_prev_3m", "change_pct"]].reset_index()
               .rename(columns={"index": "category"}).to_dict("records"),
               "anomalies": [{"description": r.description, "amount": round(-r.amount, 2), "category": r.category}
                             for r in ins["anomalies"].itertuples()],
               "forecast_next_month_discretionary": ins["forecast_total_discretionary"]}
    if ana:
        ev |= {"alerts": [a["message"] for a in ana["alerts"]][:8],
               "goals": [{k: g[k] for k in ("name", "target", "saved", "needed_per_month", "on_track")}
                         for g in ana["goals"]],
               "safe_to_spend_next_month": ana["safe_to_spend_next_month"],
               "limits": ana["limits"][["category", "limit", "spent", "used_pct", "status", "suggested_limit",
                                        "overspend_risk_next_month"]].to_dict("records"),
               "affordability": ana.get("affordability")}
    return ev


def template_advice(ev: dict) -> list[str]:
    tips = []
    focus = ev.get("intent", "review_month")
    if ev.get("affordability"):
        a = ev["affordability"]
        verdict = {"comfortable": "looks affordable", "tight": "is possible but tight",
                   "not_affordable": "would push you below zero"}[a["verdict"]]
        tips.append(f"Spending £{a['amount']:,.0f} on {a['item']} {verdict}: safe-to-spend goes from "
                    f"£{a['safe_to_spend_before']:,.0f} to £{a['safe_to_spend_after']:,.0f}.")
    if focus in ("can_i_afford", "goal_status"):
        for g in ev.get("goals", []):
            tips.append(f"{g['name']}: £{g['saved']:,.0f} of £{g['target']:,.0f} saved; it needs "
                        f"£{g['needed_per_month']:,.0f}/month — " + ("on track." if g["on_track"] else "behind."))
        if "safe_to_spend_next_month" in ev:
            tips.append(f"After bills, typical spending and goal savings, about £{ev['safe_to_spend_next_month']:,.0f}"
                        f" is safe to spend next month.")
        return tips
    for l in sorted(ev.get("limits", []), key=lambda r: -r["used_pct"]):
        if l["status"] == "over":
            tips.append(f"{l['category']} is over its limit: £{l['spent']:,.0f} spent against £{l['limit']:,.0f}.")
            if l["suggested_limit"] > 1.2 * l["limit"]:
                tips.append(f"Your typical {l['category']} spending suggests a realistic limit of about "
                            f"£{l['suggested_limit']:,.0f}; either raise the limit or plan to cut back.")
    risky = [l for l in ev.get("limits", []) if l["status"] != "over" and l["overspend_risk_next_month"] >= 0.5]
    if risky:
        r = max(risky, key=lambda l: l["overspend_risk_next_month"])
        tips.append(f"Next month, {r['category']} has a {r['overspend_risk_next_month']:.0%} chance of going over "
                    f"its £{r['limit']:,.0f} limit, so keep an eye on it early.")
    for c in ev.get("top_categories", []):
        if c["change_pct"] == c["change_pct"] and c["change_pct"] > 20 and c["avg_prev_3m"] > 20:
            tips.append(f"{c['category']} is up {c['change_pct']:.0f}% (£{c['this_month']:,.0f} vs a 3-month "
                        f"average of £{c['avg_prev_3m']:,.0f}). Check whether that was planned.")
    for a in ev.get("anomalies", [])[:2]:
        tips.append(f"Review '{a['description']}' (£{a['amount']:,.2f}) — it is unusual for your {a['category']} "
                    f"spending. If it was a one-off, no action needed.")
    for g in ev.get("goals", []):
        if not g["on_track"]:
            tips.append(f"Your {g['name']} goal needs £{g['needed_per_month']:,.0f}/month; this month you kept "
                        f"£{ev.get('net', 0):,.0f}. Consider moving the deadline or trimming a top category.")
        else:
            tips.append(f"You're on track for {g['name']} (£{g['saved']:,.0f} of £{g['target']:,.0f}).")
    if "safe_to_spend_next_month" in ev:
        tips.append(f"After bills, typical spending and goal savings, about £{ev['safe_to_spend_next_month']:,.0f} "
                    f"is safe to spend next month.")
    return tips[:7]


LLM_SYSTEM = ("Rewrite the sentence in friendly, plain English for a university student, in one short sentence. "
              "Keep every number and £ amount exactly as written and keep the same meaning. Do not add facts. "
              "Reply with the rewritten sentence only.")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
POLARITY = {"over", "under", "exceed", "exceeds", "exceeded", "within", "below", "above", "behind", "not", "no",
            "unusual", "affordable", "track", "safe", "more", "less", "increase", "decrease", "up", "down"}
STOP = set("a an the of to for and or is are your you it its this that on in at be by with as about so if "
           "was were has have can will".split())


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in NUM.findall(text)}


def faithful(output: str, facts: list[str]) -> tuple[bool, list[float]]:
    """All numbers in the output must appear in the facts (tolerance 0.5 for rounding)."""
    allowed = set().union(*(numbers(f) for f in facts)) if facts else set()
    bad = [x for x in numbers(output) if not any(abs(x - a) <= 0.5 for a in allowed)]
    return not bad, bad


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 1}


def grounded(bullet: str, facts: list[str], min_overlap: float = 0.35) -> bool:
    """A bullet must share enough content words with at least one fact."""
    b = words(bullet)
    return bool(b) and max(len(b & words(f)) / len(b) for f in facts) >= min_overlap


def check_rewrite(fact: str, rewrite: str) -> tuple[bool, str]:
    """Accept an LLM rewrite of ONE fact only if it keeps the same numbers, enough of the same content words,
    and introduces no meaning-changing (polarity) words."""
    if not rewrite or len(rewrite) > 2.2 * len(fact) + 40:
        return False, "empty or too long"
    fn, rn = numbers(fact), numbers(rewrite)
    if not all(any(abs(x - y) <= 0.5 for y in fn) for x in rn) or not all(any(abs(x - y) <= 0.5 for y in rn) for x in fn):
        return False, "numbers changed"
    fw, rw = words(fact), words(rewrite)
    if rw and len(fw & rw) / len(fw) < 0.5:
        return False, "meaning drifted (low word overlap)"
    added = (rw & POLARITY) - fw
    if added:
        return False, "added meaning-changing word: " + ", ".join(sorted(added))
    lost = (fw & POLARITY) - rw
    if lost:
        return False, "dropped meaning-changing word: " + ", ".join(sorted(lost))
    return True, "ok"


def llm_rewrite(facts: list[str]) -> tuple[list[str], float, list[dict]]:
    """Rewrite each fact separately; keep the original fact wherever the rewrite fails the checks."""
    out, log, total = [], [], 0.0
    for f in facts:
        text, secs = llm.chat(LLM_SYSTEM, f, max_new_tokens=70)
        total += secs
        text = text.strip().strip('"').split("\n")[0].strip()
        ok, why = check_rewrite(f, text)
        out.append(text if ok else f)
        log.append({"fact": f, "rewrite": text, "accepted": ok, "reason": why})
    return out, round(total, 2), log


class BudgetAgent:
    name = "budget"

    def __init__(self, use_llm: bool | None = None):
        self.use_llm = llm.available() if use_llm is None else (use_llm and llm.available())

    def run(self, ctx: Context, payload: dict) -> AgentResult:
        ev = evidence(ctx)
        facts = template_advice(ev)
        source, tips, extra = "template", facts, {}
        if self.use_llm and facts and payload.get("use_llm", True):
            try:
                out, secs, log = llm_rewrite(facts)
                acc = sum(l["accepted"] for l in log)
                extra = {"llm_seconds": secs, "llm_rewrites": log, "llm_accepted": acc, "llm_rejected": len(log) - acc,
                         "llm_faithful": faithful(" ".join(out), facts)[0]}
                source = f"local LLM, {acc}/{len(log)} rewrites passed checks"
                tips = out
            except Exception as e:  # never fail the workflow because of the LLM
                extra = {"llm_error": type(e).__name__}
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                r = OpenAI().chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": json.dumps(ev, default=str)}])
                tips = [t.strip("-• ").strip() for t in r.choices[0].message.content.split("\n") if t.strip()]
                source = "llm"
            except Exception as e:  # fall back safely, never fail the workflow
                tips.append(f"(LLM unavailable: {type(e).__name__}; template advice shown)")
        return AgentResult(agent=self.name, output={"advice": tips, "facts": facts, "evidence": ev,
                                                    "generator": source, **extra},
                           notes=[f"{len(tips)} recommendation(s) via {source}"])
