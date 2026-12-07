"""Orchestrator intent classifier: routes a user message to a workflow.

Training phrases are generated from templates; the TEST set is separately hand-written paraphrases
(different wording) so the score reflects generalisation, not template memorisation.
"""
import itertools
import json
import random
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
random.seed(0)

TEMPLATES = {
    "record": ["{v} my {doc}", "{v} this {doc}", "here is my {doc}", "{v} {doc} for {m}", "add these transactions",
               "import my bank {doc}", "record my spending from {doc}"],
    "review_month": ["review my {m}", "how did I do in {m}", "summary of {m} spending", "show my {m} report",
                     "where did my money go in {m}", "monthly review please", "analyse my spending this month",
                     "what are my spending trends", "give me insights for {m}"],
    "can_i_afford": ["can I afford {x}", "is it ok to spend {a} on {x}", "should I buy {x} for {a}",
                     "do I have enough for {x}", "can I spend {a} this week", "will {a} on {x} break my budget"],
    "goal_status": ["how is my {g} goal", "am I on track to save for {g}", "progress on my {g}",
                    "when will I reach my {g} goal", "how much more for {g}", "savings goal status"],
}
FILL = {"v": ["upload", "import", "add", "load", "process"], "doc": ["statement", "csv", "bank file", "transactions"],
        "m": ["november", "october", "this month", "last month", "december"],
        "x": ["a laptop", "new trainers", "a trip to paris", "concert tickets", "a phone", "dinner out"],
        "a": ["£50", "£200", "£900", "£30", "£120"], "g": ["emergency fund", "holiday", "laptop", "deposit"]}
TEST = [("I've got my HSBC export, please take it", "record"), ("process the file I attached", "record"),
        ("put last month's transactions in", "record"), ("break down my November for me", "review_month"),
        ("what changed in my spending recently", "review_month"), ("month end summary", "review_month"),
        ("any unusual spending this month?", "review_month"), ("is a £60 gig ticket ok right now", "can_i_afford"),
        ("could I buy headphones for £150", "can_i_afford"), ("would £400 flights hurt my budget", "can_i_afford"),
        ("am I going to hit my emergency fund", "goal_status"), ("how far off is my holiday savings", "goal_status"),
        ("goal progress", "goal_status"), ("load my statement csv", "record"),
        ("treat myself to a £80 jacket - fine?", "can_i_afford"), ("how much have I saved toward my laptop", "goal_status"),
        ("here's the csv from my bank", "record"), ("can you read this statement", "record"),
        ("import the transactions file", "record"), ("I exported my Monzo history", "record"),
        ("sync these payments into my ledger", "record"), ("where is all my money going", "review_month"),
        ("give me a recap of the last 30 days", "review_month"), ("did I overspend anywhere?", "review_month"),
        ("show me my biggest spending categories", "review_month"), ("how was October compared to September", "review_month"),
        ("is buying a £300 bike sensible this month", "can_i_afford"), ("can I go to a £45 festival", "can_i_afford"),
        ("would a £20 takeaway tonight be ok", "can_i_afford"), ("I want new headphones, £99, yes or no", "can_i_afford"),
        ("am I saving enough for my deposit", "goal_status"), ("when do I hit my £2000 target", "goal_status"),
        ("check my savings targets", "goal_status"), ("how close is the laptop fund", "goal_status"),
        ("track my holiday pot", "goal_status"), ("break down where my cash went last month", "review_month"),
        ("upload", "record"), ("analyse spending patterns", "review_month"),
        ("can I afford rent and a gym membership", "can_i_afford"), ("progress update on savings", "goal_status")]


def expand():
    rows = []
    for intent, temps in TEMPLATES.items():
        for t in temps:
            keys = [k for k in FILL if "{" + k + "}" in t]
            combos = list(itertools.product(*[FILL[k] for k in keys])) or [()]
            for c in random.sample(combos, min(12, len(combos))):
                rows.append((t.format(**dict(zip(keys, c))), intent))
    return rows


def main():
    train = expand()
    X, y = zip(*train)
    model = Pipeline([("f", FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)))])),
                      ("clf", LogisticRegression(C=10, max_iter=2000))]).fit(X, y)
    tx, ty = zip(*TEST)
    pred = model.predict(tx)
    def rule_router(t):  # the original keyword router, used as baseline
        t = t.lower()
        if "afford" in t or "can i spend" in t:
            return "can_i_afford"
        if "goal" in t or "save" in t:
            return "goal_status"
        if "review" in t or "month" in t or "summary" in t:
            return "review_month"
        return "record"
    res = {"baseline_keyword_router_accuracy": round(accuracy_score(ty, [rule_router(t) for t in tx]), 3),
           "train_examples": len(train), "test_paraphrases": len(TEST),
           "test_accuracy": round(accuracy_score(ty, pred), 3),
           "errors": [(t, a, p) for t, a, p in zip(tx, ty, pred) if a != p],
           "report": classification_report(ty, pred, output_dict=True, zero_division=0)}
    joblib.dump(model, ROOT / "models" / "intent.joblib")
    (ROOT / "results" / "intent_metrics.json").write_text(json.dumps(res, indent=2))
    print(res["train_examples"], "train;", "test acc", res["test_accuracy"], "errors:", res["errors"])


if __name__ == "__main__":
    main()
