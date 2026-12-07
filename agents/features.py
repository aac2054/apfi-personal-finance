"""Feature engineering shared by training scripts and agents."""
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from agents.text import normalise

FIXED_PAT = re.compile(r"\b(dd|rent|council|payroll|student finance)\b")


def merchant_key(desc: str) -> str:
    toks = [t for t in normalise(desc).replace("pending", "").split() if t != "0" and len(t) > 1]
    return " ".join(toks[:2]) or "unknown"


def anomaly_features(df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-transaction features vs the user's own history (history defaults to df itself)."""
    hist = df if history is None else history
    spend_h = hist[hist["amount"] < 0].copy()
    spend_h["abs"] = -spend_h["amount"]
    spend_h["mkey"] = spend_h["description"].map(merchant_key)
    cat_stats = spend_h.groupby("category")["abs"].agg(["median", "std"]).fillna(1.0)
    mer_med = spend_h.groupby("mkey")["abs"].median()
    mer_cnt = spend_h.groupby("mkey").size()

    x = pd.DataFrame(index=df.index)
    a = (-df["amount"]).clip(lower=0.01)
    mkey = df["description"].map(merchant_key)
    cmed = df["category"].map(cat_stats["median"]).fillna(a.median())
    cstd = df["category"].map(cat_stats["std"]).replace(0, 1).fillna(a.std())
    x["log_amount"] = np.log1p(a)
    x["ratio_cat_median"] = np.log1p(a / cmed)
    x["z_cat"] = (a - cmed) / cstd
    x["ratio_merchant_median"] = np.log1p(a / mkey.map(mer_med).fillna(cmed))
    x["merchant_rarity"] = 1 / (1 + mkey.map(mer_cnt).fillna(0))
    x["weekday"] = pd.to_datetime(df["date"]).dt.weekday
    return x


def find_duplicates(df: pd.DataFrame, days: int = 2, threshold: int = 90, return_pairs: bool = False):
    """Fuzzy duplicate detector: same amount, within `days`, similar text. Marks the later copy."""
    d = df.copy()
    d["_dt"] = pd.to_datetime(d["date"])
    # keep digits here: different reference/store numbers mean different transactions
    d["_txt"] = d["description"].map(lambda s: re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).replace("pending", ""))
    flag = pd.Series(0, index=df.index)
    partner = pd.Series(-1, index=df.index)
    for _, g in d.groupby("amount"):
        if len(g) < 2:
            continue
        g = g.sort_values("_dt")
        idx = g.index.tolist()
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                a, b = d.loc[idx[i]], d.loc[idx[j]]
                if (b["_dt"] - a["_dt"]).days > days:
                    break
                if flag[idx[i]] == 0 and fuzz.token_set_ratio(a["_txt"], b["_txt"]) >= threshold:
                    flag[idx[j]] = 1
                    partner[idx[j]] = idx[i]
    return (flag, partner) if return_pairs else flag


def exact_duplicates(df: pd.DataFrame) -> pd.Series:
    """Baseline: identical date + description + amount."""
    return df.duplicated(["date", "description", "amount"]).astype(int)
