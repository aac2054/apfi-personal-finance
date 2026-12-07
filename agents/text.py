"""Shared text preprocessing used in training AND at run time (same encoding both places)."""
import re

_DIGITS = re.compile(r"\d+")
_NOISE = re.compile(r"[^a-z0-9&\s]")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lower-case, replace digit runs with '0' (store numbers, refs), strip punctuation."""
    t = str(text).lower()
    t = _DIGITS.sub("0", t)
    t = _NOISE.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


# Keyword rules = the rule-based BASELINE the trained model is compared against.
KEYWORDS = {
    "Income": ["salary", "wage", "payroll", "deposit", "bonus", "refund", "dividend", "interest earned", "pension"],
    "Food & Dining": ["restaurant", "cafe", "coffee", "starbucks", "mcdonald", "pizza", "burger", "kfc", "grill",
                      "tesco", "sainsbury", "grocery", "market", "deli", "bakery", "food", "dining", "subway"],
    "Transportation": ["uber", "lyft", "taxi", "fuel", "petrol", "shell", "bp ", "parking", "train", "rail", "tfl",
                       "bus", "airline", "metro", "toll", "transit"],
    "Shopping & Retail": ["amazon", "walmart", "target", "ebay", "store", "shop", "retail", "mall", "ikea", "argos"],
    "Utilities & Services": ["electric", "water", "gas", "energy", "internet", "broadband", "mobile", "phone",
                             "utility", "council", "telecom", "vodafone", "verizon"],
    "Healthcare & Medical": ["pharmacy", "medical", "hospital", "clinic", "dental", "doctor", "health", "therapy",
                             "walgreens", "cvs", "boots"],
    "Entertainment & Recreation": ["netflix", "spotify", "cinema", "movie", "theatre", "game", "gym", "concert",
                                   "ticket", "disney", "steam"],
    "Financial Services": ["bank", "fee", "loan", "insurance", "credit", "mortgage", "transfer", "atm", "invest",
                           "paypal"],
    "Government & Legal": ["tax", "hmrc", "irs", "court", "license", "licence", "passport", "visa", "legal",
                           "government", "dmv", "fine"],
    "Charity & Donations": ["charity", "donation", "foundation", "red cross", "unicef", "oxfam", "church", "relief",
                            "trust"],
}


def keyword_categorise(text: str) -> str | None:
    t = f" {normalise(text)} "
    best, hits = None, 0
    for cat, words in KEYWORDS.items():
        n = sum(1 for w in words if w in t)
        if n > hits:
            best, hits = cat, n
    return best
