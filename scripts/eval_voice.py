"""Voice input evaluation: synthetic speech (espeak-ng, UK + US voices) → Whisper-tiny → Orchestrator.
Measures word error rate (WER), routing accuracy from the transcript, and amount extraction."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import llm  # noqa: E402
from agents.orchestrator import AMOUNT, Orchestrator, words_to_digits  # noqa: E402

QUESTIONS = [("Can I afford a jacket for 150 pounds?", "can_i_afford", 150),
             ("Review my November spending", "review_month", None),
             ("How is my emergency fund goal?", "goal_status", None),
             ("Upload my bank statement", "record", None),
             ("Is it okay to spend 40 pounds on dinner?", "can_i_afford", 40),
             ("Where did my money go this month?", "review_month", None),
             ("Am I on track to save for a laptop?", "goal_status", None),
             ("Should I buy concert tickets for 85 pounds?", "can_i_afford", 85),
             ("Give me a summary of my spending", "review_month", None),
             ("Import these transactions", "record", None),
             ("How much more do I need for my holiday goal?", "goal_status", None),
             ("Can I spend 200 pounds on a new phone?", "can_i_afford", 200)]
VOICES = ["en-gb", "en-us"]


def norm(t):
    return re.sub(r"[^a-z0-9 ]", " ", t.lower().replace("£", " ").replace("okay", "ok")).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(1, len(r))


def main():
    orch = Orchestrator({}, use_llm=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for v in VOICES:
            for k, (q, intent, amount) in enumerate(QUESTIONS):
                wav = Path(tmp) / f"{v}_{k}.wav"
                subprocess.run(["espeak-ng", "-v", v, "-s", "150", "-w", str(wav), q], check=True)
                text = llm.transcribe(wav.read_bytes())
                pred, conf, by = orch.classify(text)
                m = AMOUNT.search(words_to_digits(text))
                got = float((m.group(1) or m.group(2)).replace(",", "")) if m else None
                rows.append({"voice": v, "spoken": q, "transcript": text, "wer": round(wer(q, text), 3),
                             "intent_ok": pred == intent, "amount_ok": (got == amount) if amount else None,
                             "decided_by": by})
    amt = [r["amount_ok"] for r in rows if r["amount_ok"] is not None]
    res = {"clips": len(rows), "voices": VOICES, "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 3),
           "intent_accuracy_from_speech": round(float(np.mean([r["intent_ok"] for r in rows])), 3),
           "amount_extraction_accuracy": round(float(np.mean(amt)), 3), "rows": rows}
    (ROOT / "results" / "voice_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in rows[:6]:
        print(r["voice"], "|", r["spoken"], "->", r["transcript"], "| intent ok:", r["intent_ok"])


if __name__ == "__main__":
    main()
