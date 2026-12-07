"""Tools & data layer: SQLite store for profiles, transactions, user corrections and agent runs."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

import os

DB = Path(os.getenv("APFI_DB", Path(__file__).resolve().parents[1] / "data" / "apfi.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, profile_json TEXT NOT NULL, updated_at TEXT);
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, user_id TEXT, created_at TEXT, request TEXT, intent TEXT,
    decided_by TEXT, plan TEXT, total_ms REAL, advice_json TEXT, trace_json TEXT);
CREATE TABLE IF NOT EXISTS transactions (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, user_id TEXT, date TEXT,
    description TEXT, amount REAL, category TEXT, confidence REAL, source TEXT, needs_review INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(run_id));
CREATE TABLE IF NOT EXISTS corrections (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, description TEXT,
    old_category TEXT, category TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS ix_tx_user ON transactions(user_id, date);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or DB)  # read the module-level DB at call time (it can be switched per session)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_profile(user_id: str, default: dict) -> dict:
    with connect() as con:
        row = con.execute("SELECT profile_json FROM profiles WHERE user_id=?", (user_id,)).fetchone()
    if row:
        return json.loads(row[0])
    save_profile(user_id, default)
    return default


def save_profile(user_id: str, profile: dict) -> None:
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO profiles VALUES (?,?,?)", (user_id, json.dumps(profile), now()))


def save_run(ctx) -> str:
    """Persist one orchestrated run: its trace, advice and the cleaned transactions."""
    run_id = uuid.uuid4().hex[:12]
    o = next((t for t in ctx.trace if t.get("agent") == "orchestrator"), {})
    total = sum(t.get("elapsed_ms", 0) for t in ctx.trace)
    trace = [{k: v for k, v in t.items() if k != "output"} for t in ctx.trace]
    advice = ctx.results["budget"].output["advice"] if "budget" in ctx.results else []
    with connect() as con:
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (run_id, ctx.user_id, now(), ctx.request, o.get("intent"), o.get("decided_by"),
                     " > ".join(o.get("plan", [])), total, json.dumps(advice), json.dumps(trace, default=str)))
        if "ingestion" in ctx.results:
            tx = ctx.results["ingestion"].output["transactions"]
            con.executemany(
                "INSERT INTO transactions (run_id,user_id,date,description,amount,category,confidence,source,"
                "needs_review) VALUES (?,?,?,?,?,?,?,?,?)",
                [(run_id, ctx.user_id, str(r.date), r.description, float(r.amount), r.category, float(r.confidence),
                  r.source, int(r.needs_review)) for r in tx.itertuples()])
    return run_id


def add_corrections(user_id: str, rows: pd.DataFrame) -> int:
    with connect() as con:
        con.executemany("INSERT INTO corrections (user_id,description,old_category,category,created_at) "
                        "VALUES (?,?,?,?,?)",
                        [(user_id, r.description, r.old_category, r.category, now()) for r in rows.itertuples()])
    return len(rows)


def corrections(user_id: str | None = None) -> pd.DataFrame:
    if not DB.exists():
        return pd.DataFrame(columns=["description", "category"])
    with connect() as con:
        q = "SELECT description, category FROM corrections" + (" WHERE user_id=?" if user_id else "")
        return pd.read_sql_query(q, con, params=(user_id,) if user_id else ())


def table(name: str, limit: int = 50) -> pd.DataFrame:
    with connect() as con:
        order = "created_at DESC" if name in ("runs", "corrections") else "id DESC"
        if name == "profiles":
            order = "updated_at DESC"
        return pd.read_sql_query(f"SELECT * FROM {name} ORDER BY {order} LIMIT {int(limit)}", con)


def counts() -> dict:
    with connect() as con:
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("profiles", "runs", "transactions", "corrections")}
