"""Agent 1 — Ingestion: validate → deduplicate → categorise (trained model) → flag for review."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from agents.base import AgentResult, Context
from agents.features import find_duplicates, merchant_key

MODELS = Path(__file__).resolve().parents[1] / "models"
REVIEW_THRESHOLD = 0.70  # below this confidence the user confirms the category




def build_memory(history: pd.DataFrame | None) -> pd.DataFrame:
    """merchant_key -> most frequent confirmed category and how consistent it is (share)."""
    frames = []
    if history is not None and len(history) and "category" in history:
        frames.append(history[["description", "category"]])
    from agents import db
    c = db.corrections()
    if len(c):
        frames += [c] * 3  # explicit user corrections (SQLite) count more than passive history
    if not frames:
        return pd.DataFrame(columns=["category", "share"])
    h = pd.concat(frames)
    h = h[h["category"] != "Income"]
    h["k"] = h["description"].map(merchant_key)
    counts = h.groupby(["k", "category"]).size().rename("n").reset_index()
    tot = counts.groupby("k")["n"].transform("sum")
    counts["share"] = counts["n"] / tot
    top = counts.sort_values("n", ascending=False).drop_duplicates("k").set_index("k")
    return top[(top["n"] >= 2) & (top["share"] >= 0.6)][["category", "share"]]


class IngestionAgent:
    name = "ingestion"

    def __init__(self):
        self.model = joblib.load(MODELS / "categoriser.joblib")

    def run(self, ctx: Context, payload: dict) -> AgentResult:
        raw: pd.DataFrame = payload["statement"].copy()
        raw.columns = [c.strip().lower() for c in raw.columns]
        missing = {"date", "description", "amount"} - set(raw.columns)
        if missing:
            raise ValueError(f"Statement is missing columns: {sorted(missing)}")
        df = raw[["date", "description", "amount"]].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        invalid = int(df[["date", "amount"]].isna().any(axis=1).sum())
        df = df.dropna(subset=["date", "amount"]).reset_index(drop=True)

        flag, partner = find_duplicates(df, return_pairs=True)
        df["duplicate_of"] = [int(p) if f else None for f, p in zip(flag, partner)]
        df["is_duplicate"] = flag.astype(bool)

        proba = self.model.predict_proba(df["description"])
        df["category"] = self.model.classes_[proba.argmax(axis=1)]
        df["confidence"] = proba.max(axis=1).round(3)
        df["source"] = "model"
        # personal merchant memory: confirmed past categories + user corrections override the global model
        memory = build_memory(payload.get("history"))
        if len(memory):
            keys = df["description"].map(merchant_key)
            hit = keys.isin(memory.index)
            df.loc[hit, "category"] = keys[hit].map(memory["category"])
            df.loc[hit, "confidence"] = keys[hit].map(memory["share"]).round(3)
            df.loc[hit, "source"] = "memory"
        df.loc[df["amount"] > 0, "category"] = "Income"  # money in is income by definition
        df.loc[df["amount"] > 0, "confidence"] = 1.0
        df["needs_review"] = df["confidence"] < REVIEW_THRESHOLD
        clean = df[~df["is_duplicate"]].reset_index(drop=True)

        return AgentResult(
            agent=self.name,
            output={"transactions": clean, "removed_duplicates": df[df["is_duplicate"]],
                    "rows_in": len(raw), "invalid_rows": invalid, "duplicates_removed": int(flag.sum()),
                    "rows_out": len(clean), "needs_review": int(clean["needs_review"].sum()),
                    "mean_confidence": round(float(clean["confidence"].mean()), 3)},
            confidence=round(float(clean["confidence"].mean()), 3),
            notes=[f"{int(flag.sum())} duplicate(s) removed",
                   f"{int((clean['source'] == 'memory').sum())} row(s) categorised from personal merchant memory, "
                   f"{int((clean['source'] == 'model').sum())} by the trained model",
                   f"{int(clean['needs_review'].sum())} low-confidence row(s) sent for user review"],
        )
