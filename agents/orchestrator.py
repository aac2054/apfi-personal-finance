"""Orchestrator: classify intent (trained model), plan the route, run agents, keep a trace."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib

from agents.base import Context, run_logged

MODELS = Path(__file__).resolve().parents[1] / "models"

ROUTES: dict[str, list[str]] = {
    "record": ["ingestion"],
    "review_month": ["ingestion", "advisor", "analysis", "budget"],
    "can_i_afford": ["ingestion", "advisor", "analysis", "budget"],
    "goal_status": ["ingestion", "advisor", "analysis", "budget"],
}
AMOUNT = re.compile(r"£\s?(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s?(?:pounds?|quid|gbp)\b", re.I)


PLANNER_SYSTEM = (
    "You route requests for a personal-finance assistant. Reply with exactly one label:\n"
    "record = the user gives or uploads bank transactions or a statement file\n"
    "review_month = the user wants a summary, trends or where money went\n"
    "can_i_afford = the user asks if they can afford or should buy/spend on something\n"
    "goal_status = the user asks about a savings goal, target or progress\n"
    "Answer with the label only.")
LABELS = list(ROUTES)


def llm_route(message: str) -> str | None:
    from agents import llm
    text, _ = llm.chat(PLANNER_SYSTEM, message, max_new_tokens=8)
    text = text.lower()
    return next((l for l in LABELS if l in text or l.replace("_", " ") in text), None)


UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
NUMWORD = re.compile(r"\b(?:(?:" + "|".join(list(UNITS) + list(TENS) + ["hundred", "thousand", "and"]) +
                     r")[\s-]*)+\b", re.I)


def words_to_digits(text: str) -> str:
    """'one hundred and fifty pounds' -> '150 pounds' (speech transcripts often spell numbers out)."""
    def conv(m):
        toks = [t for t in re.split(r"[\s-]+", m.group(0).lower()) if t and t != "and"]
        if not toks:
            return m.group(0)
        total, cur = 0, 0
        for t in toks:
            if t in UNITS:
                cur += UNITS[t]
            elif t in TENS:
                cur += TENS[t]
            elif t == "hundred":
                cur = max(cur, 1) * 100
            elif t == "thousand":
                total += max(cur, 1) * 1000
                cur = 0
        return f"{total + cur} " if m.group(0).endswith(" ") else str(total + cur)
    return NUMWORD.sub(conv, text)


class Orchestrator:
    """Hybrid planner: trained intent classifier first; if it is unsure (< CONF), the local LLM decides."""
    name = "orchestrator"
    CONF = 0.6

    def __init__(self, agents: dict, use_llm: bool | None = None):
        from agents import llm
        self.agents = agents
        self.intent = joblib.load(MODELS / "intent.joblib")
        self.use_llm = llm.available() if use_llm is None else (use_llm and llm.available())

    def classify(self, message: str) -> tuple[str, float, str]:
        p = self.intent.predict_proba([message])[0]
        i = p.argmax()
        label, conf = str(self.intent.classes_[i]), round(float(p[i]), 3)
        if conf < self.CONF and self.use_llm:
            try:
                l2 = llm_route(message)
                if l2:
                    return l2, conf, "local LLM (classifier unsure)"
            except Exception:
                pass
        return label, conf, "trained classifier"

    def handle(self, ctx: Context, payload: dict[str, Any]) -> Context:
        intent, conf, decided_by = self.classify(ctx.request)
        m = AMOUNT.search(words_to_digits(ctx.request))
        if m:
            payload["amount"] = float((m.group(1) or m.group(2)).replace(",", ""))
            item = re.sub(r"(can i afford|is it ok to spend|should i buy|£\s?\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s?"
                          r"(?:pounds?|quid|gbp)|\bon\b|\bfor\b|\?|\.)", " ", words_to_digits(ctx.request), flags=re.I)
            payload["item"] = " ".join(item.split()) or "this purchase"
        ctx.trace.append({"agent": self.name, "intent": intent, "intent_confidence": conf, "decided_by": decided_by,
                          "plan": ROUTES[intent], "extracted": {k: payload.get(k) for k in ("amount", "item")}})
        for name in ROUTES[intent]:
            result = run_logged(self.agents[name], ctx, payload)
            payload = {**payload, **{k: v for k, v in result.output.items()
                                     if k in ("transactions",)}}  # cleaned data flows downstream
        return ctx


def build() -> Orchestrator:
    from agents.advisor import AdvisorAgent
    from agents.analysis import AnalysisAgent
    from agents.budget import BudgetAgent
    from agents.ingestion import IngestionAgent
    return Orchestrator({"ingestion": IngestionAgent(), "advisor": AdvisorAgent(), "analysis": AnalysisAgent(),
                         "budget": BudgetAgent()})
