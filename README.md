# Adaptive Personal Finance Intelligence (APFI)

CN7050 Intelligent Systems coursework (UEL, 2026-27), individual project.
A multi-agent decision support system for personal budgeting. Trained models do the
perception work (categorise, detect anomalies, forecast), an orchestrator routes
requests, and an LLM explains results. The user always makes the final money decision.

**Report due:** Wednesday 16 December 2026 (Turnitin, no late submission).
**Presentation:** 15 min, in person, lab slot in Week 11 or 12.

## Workflow (matches the submitted chart)

```
User (chat · voice · app)            voice → Whisper-tiny speech-to-text (local)
        │
  Orchestrator ── trained intent classifier; local LLM (Qwen2.5-0.5B) decides when the classifier is unsure
        │          routes: record | review_month | can_i_afford | goal_status
  1. Ingestion Agent  validate → fuzzy de-duplicate → categorise (trained TF-IDF + logistic regression,
                      domain-adapted) + personal merchant memory → low-confidence rows to user review
  2. Advisor Agent    trends vs 3-month average · unusual spending (Isolation Forest hybrid) ·
                      next-month forecast (Holt-Winters)
  3. Analysis Agent   limits & goals · trained limit recommender (quantile gradient boosting) ·
                      trained overspend early-warning (gradient boosting classifier) · safe-to-spend
  4. Budget Agent     grounded facts → local LLM rewrites each fact → checks (numbers, meaning,
                      polarity) → original fact kept if a rewrite fails
        │
  Tools & data layer: SQLite (profiles, runs + traces, transactions, corrections) · trained models
```

## Folder layout

| Folder | What goes there |
|---|---|
| `data/raw/` | Downloaded datasets (git-ignored) |
| `data/processed/` | Cleaned splits (created by `prepare_data.py`, git-ignored) |
| `data/synthetic/` | Generated user ledger with planted anomalies |
| `notebooks/` | EDA, baseline, training, evaluation (run in Google Colab) |
| `agents/` | Agent classes and the orchestrator |
| `models/` | Trained models (categoriser, anomaly, forecaster, intent, limit recommender, overspend risk); `models/llm/` = local Qwen2.5-0.5B-Instruct + Whisper-tiny |
| `results/` | Metrics JSON, charts, use-case trace, UI screenshots |
| `app/` | Streamlit user interface |
| `docs/` | Brief summary, results notes, report outline, workflow diagram |
| `scripts/` | Data preparation, training, evaluation and download scripts |

## Run the app

**Windows:** double-click `run_apfi.bat` (uses Python 3.13, creates `.venv`, installs everything, opens the browser).

**Any OS:**
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt      # core app (trained models are included in models/)
pip install -r requirements-ai.txt   # optional: local AI model + voice
python scripts/download_llms.py      # optional: downloads Qwen2.5-0.5B-Instruct + Whisper-tiny (~1.1 GB)
streamlit run app/streamlit_app.py
```
Choose **Use demo** in the sidebar, or upload a CSV with `date,description,amount`.
Without the local AI files the app still runs; the Budget agent then uses its verified template advice.

## Retrain everything (about 25 minutes on CPU)

```bash
python scripts/prepare_data.py              # dedupe, 70/15/15 split, external mapping
python scripts/make_synthetic.py            # labelled 24-month ledger
python scripts/train_categoriser.py         # keyword baseline vs NB / SVC / LR
python scripts/train_categoriser_adaptive.py  # domain adaptation + learning curve (deployed model)
python scripts/eval_memory.py               # personal merchant memory
python scripts/train_insight.py             # dedup, Isolation Forest, forecasting
python scripts/train_intent.py              # orchestrator intent classifier
python scripts/train_analysis.py            # Analysis agent: limit recommender + overspend early warning
python scripts/ablation.py                  # remove one capability at a time
python scripts/eval_llm.py                  # local LLM: routing + Budget agent advice evaluation
python scripts/eval_voice.py                # voice: speech -> Whisper -> routing (needs espeak-ng)
python scripts/run_use_case.py Review my November spending
```
Or run `notebooks/APFI_pipeline.ipynb` in Google Colab.
The raw Hugging Face datasets are not stored in the repository: download them as described in `data/README.md` before retraining.

## Headline results

| Component | Baseline | APFI |
|---|---|---|
| Categoriser macro-F1 (in-domain / real bank text) | 0.30 / 0.36 | 0.986 / 0.97 |
| Duplicate detection F1 | 0.00 | 1.00 |
| Unusual-spend F1 | 0.46 | 0.80 |
| Monthly forecast MAPE | 25.4% | 18.1% |
| Suggested limits, unseen users (pinball loss) | 11.6 | 9.11 |
| Overspend early warning, unseen users (ROC-AUC) | 0.61 | 0.85 |
| Orchestrator routing, 40 unseen phrases (accuracy) | 0.375 | 0.95 |
| Budget advice: sentences changing meaning (per answer) | 3.3 (unchecked LLM) | 0 |

Full write-up: `docs/results_for_report.md`.

## Docs

- `docs/coursework_brief.md` — what the brief asks for and how marks map to the work
- `docs/results_for_report.md` — all results, mapped to the marking scheme
- `docs/report_outline.md` — report structure and evidence per section
- `docs/workflow.png` / `docs/workflow.mmd` — workflow diagram
- `data/README.md` — dataset cards
