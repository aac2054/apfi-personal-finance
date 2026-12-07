"""Synthetic user ledger with labelled ground truth (no real personal data).

Persona: MSc student in London with a part-time job, GBP, Dec 2024 – Nov 2026.
Ground truth columns: true_category, is_duplicate, is_anomaly.
- Duplicates (~2%): same merchant and amount re-posted 0–2 days later with slightly different text.
- Anomalies (~2.5%): amount 3–8x the merchant's normal, or a one-off large unusual purchase.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)

# merchant text variants, category, mean amount, sd, visits per week
MERCHANTS = [
    (["TESCO STORES 0{n} LONDON", "Tesco Express Woolwich", "TESCO STORE {n}"], "Food & Dining", 18, 7, 2.0),
    (["SAINSBURYS S/MKT {n}", "Sainsbury's Local"], "Food & Dining", 14, 6, 0.8),
    (["PRET A MANGER {n}", "COSTA COFFEE {n} LONDON", "Starbucks Store {n}"], "Food & Dining", 5, 2, 2.5),
    (["Deliveroo *Order {n}", "UBER *EATS {n}"], "Food & Dining", 21, 6, 0.6),
    (["TFL TRAVEL CH", "TfL Contactless {n}"], "Transportation", 4.2, 1.5, 6.0),
    (["TRAINLINE.COM {n}", "SOUTHWESTERN RAILWAY"], "Transportation", 11, 4, 1.0),
    (["UBER *TRIP {n}"], "Transportation", 14, 5, 0.25),
    (["AMAZON.CO.UK*{n}", "AMZNMktplace {n}"], "Shopping & Retail", 22, 12, 0.8),
    (["PRIMARK {n} LONDON", "ARGOS LTD {n}"], "Shopping & Retail", 25, 10, 0.25),
    (["BOOTS {n} WOOLWICH"], "Healthcare & Medical", 9, 4, 0.3),
    (["NETFLIX.COM", "SPOTIFY P{n}"], "Entertainment & Recreation", 9.99, 0.5, 0.46),
    (["ODEON CINEMAS {n}", "PURE GYM LTD"], "Entertainment & Recreation", 15, 6, 0.4),
    (["HSBC ACCOUNT FEE", "PAYPAL *TRANSFER {n}"], "Financial Services", 6, 3, 0.25),
    (["BRITISH RED CROSS", "OXFAM DONATION {n}"], "Charity & Donations", 8, 3, 0.12),
]
FIXED_MONTHLY = [  # day, text, category, amount
    (1, "RENT PAYMENT CLUBB CLOSE", "Utilities & Services", 750.0),
    (5, "THAMES WATER DD", "Utilities & Services", 28.0),
    (8, "OCTOPUS ENERGY DD", "Utilities & Services", 62.0),
    (12, "VODAFONE LTD DD", "Utilities & Services", 15.0),
    (15, "ROYAL BOROUGH GREENWICH COUNCIL TAX", "Government & Legal", 96.0),
]


def generate(seed: int = 7, mult: dict | None = None, income_scale: float = 1.0, rent: float = 750.0):
    """One synthetic user. seed=7 with defaults reproduces the demo user exactly."""
    rng = np.random.default_rng(seed)
    mult = mult or {}

    def fmt(t: str) -> str:
        return t.format(n=rng.integers(10, 9999))

    days = pd.date_range("2024-12-01", "2026-11-30", freq="D")
    rows = []
    for d in days:
        season = 1.35 if d.month == 12 else (1.1 if d.month in (8, 9) else 1.0)
        for texts, cat, mu, sd, per_week in MERCHANTS:
            for _ in range(rng.poisson(per_week / 7 * season * mult.get(cat, 1.0) ** 0.5)):
                amt = max(0.5, rng.normal(mu, sd) * (season if cat == "Shopping & Retail" else 1)) * mult.get(cat, 1.0)
                rows.append([d, fmt(rng.choice(texts)), cat, -round(amt, 2), 0, 0])
        for day, text, cat, amt in FIXED_MONTHLY:
            if d.day == day:
                drift = 1 + 0.03 * ((d.year - 2024) * 12 + d.month - 12) / 12  # small price rises
                rows.append([d, text, cat, -round((rent if "RENT" in text else amt) * drift, 2), 0, 0])
        if d.day == 25:
            rows.append([d, "STUDENT FINANCE ENGLAND MAINT", "Income", round(1100.0 * income_scale, 2), 0, 0])
        if d.weekday() == 4:
            rows.append([d, "PAYROLL WEST BYFLEET RETAIL LTD", "Income", round(rng.normal(310, 25) * income_scale, 2), 0, 0])

    df = pd.DataFrame(rows, columns=["date", "description", "true_category", "amount", "is_duplicate",
                                     "is_anomaly"]).sort_values("date").reset_index(drop=True)

    spend_idx = df.index[(df.amount < 0) & ~df.description.str.contains("RENT|DD|COUNCIL")]
    anom = rng.choice(spend_idx, size=int(0.025 * len(spend_idx)), replace=False)
    df.loc[anom, "amount"] = (df.loc[anom, "amount"] * rng.uniform(3, 8, len(anom))).round(2)
    df.loc[anom, "is_anomaly"] = 1
    one_offs = [("APPLE STORE REGENT ST", "Shopping & Retail", 899), ("EASYJET {n}", "Transportation", 240),
                ("CURRYS PC WORLD {n}", "Shopping & Retail", 549), ("GAMBLING SKYBET {n}", "Entertainment & Recreation",
                                                                     150)]
    extra = []
    for _ in range(18):
        t, c, a = one_offs[rng.integers(len(one_offs))]
        extra.append([rng.choice(days), fmt(t), c, -round(a * rng.uniform(0.8, 1.3), 2), 0, 1])

    dup_src = rng.choice(spend_idx, size=int(0.02 * len(df)), replace=False)
    dups = []
    for i in dup_src:
        r = df.loc[i].tolist()
        r[0] = r[0] + pd.Timedelta(days=int(rng.integers(0, 3)))
        r[1] = r[1].title() if rng.random() < 0.5 else r[1] + " PENDING"
        r[4] = 1
        dups.append(r)

    df = pd.concat([df, pd.DataFrame(extra + dups, columns=df.columns)]).sort_values("date").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:05d}" for i in range(len(df))])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def main() -> None:
    df = generate()
    df.to_csv(OUT / "ledger_24m.csv", index=False)
    nov = df[pd.to_datetime(df["date"]) >= "2026-11-01"][["date", "description", "amount"]]
    nov.to_csv(OUT / "demo_statement_nov2026.csv", index=False)
    print(len(df), "rows;", int(df.is_duplicate.sum()), "duplicates;", int(df.is_anomaly.sum()), "anomalies;",
          len(nov), "rows in demo statement")

    # 25 more users with different habits, for training/testing the Analysis agent across people
    users = OUT / "users"
    users.mkdir(exist_ok=True)
    cats = ["Food & Dining", "Transportation", "Shopping & Retail", "Entertainment & Recreation",
            "Healthcare & Medical", "Financial Services", "Charity & Donations"]
    meta = []
    for u in range(25):
        r = np.random.default_rng(1000 + u)
        mult = {c: float(r.uniform(0.5, 1.8)) for c in cats}
        inc, rent = float(r.uniform(0.8, 1.5)), float(r.choice([600, 700, 750, 850, 950]))
        d = generate(seed=100 + u, mult=mult, income_scale=inc, rent=rent)
        d.to_csv(users / f"user_{u:02d}.csv", index=False)
        meta.append({"user": f"user_{u:02d}", "income_scale": round(inc, 2), "rent": rent,
                     **{k: round(v, 2) for k, v in mult.items()}})
    pd.DataFrame(meta).to_csv(users / "personas.csv", index=False)
    print("25 extra synthetic users written to", users)


if __name__ == "__main__":
    main()
