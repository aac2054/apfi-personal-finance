# APFI — implementation and results, mapped to the CN7050 marking scheme

Everything below was produced by the scripts in `scripts/` (run order in `notebooks/APFI_pipeline.ipynb`).
Raw numbers: `results/*.json`. Screenshots: `results/ui/`. Write the report in your own words from these
notes (Turnitin: keep similarity under 20%). Models were trained with scikit-learn 1.7.2 (runs on Python 3.10–3.13).

---

## 1. Application and workflow (5 marks)

**Motivation.** Budgeting apps and spreadsheets rely on fixed keyword rules and fixed thresholds. Our keyword
baseline left 52% of transactions uncategorised (macro-F1 0.30), a fixed "> £100" rule caught only 29% of
unusual spending, and a keyword router understood only 38% of differently-worded requests.

**Workflow — implemented exactly as the submitted chart:**

| Chart box | Implementation | Learned component |
|---|---|---|
| User (chat, voice, app) | Streamlit app: chat, voice (microphone), CSV upload | Whisper-tiny speech-to-text (local) |
| Orchestrator (plans and routes) | Intent → route; amount/item extraction (incl. spoken numbers) | Trained intent classifier + local LLM (Qwen2.5-0.5B-Instruct) when the classifier is unsure |
| Ingestion Agent (clean, categorise) | Validate → fuzzy de-duplicate → categorise → user review | Domain-adapted TF-IDF + logistic regression; personal merchant memory |
| Advisor Agent (trends, forecasts) | Trends vs 3-month average, unusual spending, next-month forecast | Isolation Forest (+ merchant-ratio rule); Holt-Winters |
| Analysis Agent (goals and limits) | Limit status, goal progress, safe-to-spend, "can I afford" | Quantile gradient boosting (suggested limits); gradient boosting classifier (overspend early warning) |
| Budget Agent (plain-language advice) | Grounded facts → local LLM rewrite → checks | Qwen2.5-0.5B-Instruct (pre-trained), verified sentence by sentence |
| Tools & data layer | SQLite `data/apfi.db`: profiles, runs (+ full trace), transactions, corrections | — |

Orchestrator routes: `record` → Ingestion; `review_month` / `can_i_afford` / `goal_status` →
Ingestion → Advisor → Analysis → Budget.

**Objectives.** (1) Categorise transactions better than keyword rules, including real-format bank text.
(2) Detect duplicates and unusual spending, and forecast typical next-month spend. (3) Learn personal limits and
warn early about overspending. (4) Explain results in plain language without ever stating a wrong figure.
(5) Keep the user in control: review screen, editable limits/goals, full agent trace, everything stored.

## 2. AI technologies and literature (10 marks)

**Similar systems (2–3):** rule-based budgeting apps (e.g. Emma, Snoop, Monzo categories); open-banking enrichment
(Plaid / TrueLayer categorisation); FinMem — an LLM agent with layered memory (Week 8 reading), which inspired the
personal merchant memory.

**Innovative approach:** a hybrid multi-agent system — supervised ML where labels exist (categoriser, intent,
early warning), unsupervised ML where they don't (Isolation Forest), quantile regression to turn a forecast into a
personal limit, statistical forecasting where history is short, and a small local LLM used only where language
matters (routing when unsure, rewriting advice), wrapped in verification so it can never change a figure or a
meaning. Fully offline: no API keys, no data leaves the computer. Adaptation loop: user corrections (SQLite) feed
the merchant memory and the next retraining.

**Justification of methods:**

| Task | Chosen | Evidence |
|---|---|---|
| Categorise text | TF-IDF (word 1–2 + char 2–5 grams) + logistic regression | = Linear SVC F1 (0.9863 vs 0.9865) but gives probabilities for the review threshold; ~80 s CPU training; 0.065 ms/txn |
| Duplicates | Fuzzy match (same amount, ≤ 2 days, RapidFuzz ≥ 90, reference numbers kept) | exact match found 0/39 |
| Unusual spend | Isolation Forest (300 trees, contamination 0.04) + merchant-ratio rule | F1 0.80 vs 0.46 (> £100) and 0.76 (z-score) |
| Forecast | Holt-Winters (damped trend) | beat naive, 3-month mean and gradient boosting with 24 months of history |
| Suggested limit | Gradient boosting, quantile loss α = 0.85 | hits the 85% target on unseen users (0.851) |
| Early warning | Gradient boosting classifier (chosen over logistic regression on validation AUC 0.84 vs 0.76) | AUC 0.85 vs 0.61 |
| Routing | TF-IDF + LR classifier; Qwen2.5-0.5B when confidence < 0.6 | 0.95 vs 0.90 (classifier) vs 0.375 (keywords or LLM alone) |
| Advice | Qwen2.5-0.5B-Instruct per-fact rewrite + checks | 0 meaning errors vs 3.3 per answer unchecked; 17% of rewrites pass |
| Voice | Whisper-tiny (39M params) | WER 12%, routing 100% on 24 clips |
| Tools | Python, scikit-learn 1.7.2, statsmodels, RapidFuzz, PyTorch + Transformers (CPU), Streamlit, Plotly, SQLite, Google Colab | free, offline, reproducible |

## 3. Simulation and development setup (20 marks)

### 3.1 Environments and parameters (5)
- Training: Python 3.13, scikit-learn 1.7.2, statsmodels, CPU (2 cores). Reproducible in Colab.
- Local models: Qwen2.5-0.5B-Instruct (494M parameters, float32, greedy decoding, ≤ 70 new tokens per sentence);
  Whisper-tiny (English, 16 kHz). Both from Hugging Face, Apache-2.0 / MIT, stored in `models/llm/`.
- Key parameters: LR C = 8, saga; char TF-IDF max 300k features; review threshold 0.70; Isolation Forest
  contamination 0.04 (validation-tuned); quantile α = 0.85, max depth 3 (validation-tuned); early-warning
  threshold 0.30 (validation F1); orchestrator LLM fallback below 0.6 confidence. Seed 42.

**Input formats per agent:**

| Agent | Input | Format / template |
|---|---|---|
| Orchestrator | text or speech | `"Can I afford a £150 jacket?"` · WAV audio from the microphone |
| Ingestion | statement + history | CSV `date,description,amount` (negative = money out); history with `category` |
| Advisor | clean transactions | DataFrame: date, description, amount, category, confidence, source |
| Analysis | Advisor output + profile | `{"limits": {"Food & Dining": 380}, "goals": [{"name", "target", "saved", "deadline": "2027-06"}]}` |
| Budget | evidence JSON → facts | `{month, income, spent, net, top_categories, anomalies, alerts, limits, goals, safe_to_spend, affordability}` |

### 3.2 Agent tasks, datasets, initiation and outputs (5)
- **mitulshah/transaction-categorization** (Hugging Face, MIT): 4,501,043 rows, 10 categories, 5 countries → categoriser.
- **DoDataThings/us-bank-transaction-categories** (Hugging Face): 16,000 real-format bank strings; 11 of 16 labels
  mapped → 8,580 rows → external test (70%) and adaptation (30%).
- **Synthetic ledgers** (`make_synthetic.py`): demo user (2,054 transactions, Dec 2024–Nov 2026, 39 planted
  duplicates, 61 planted anomalies) + 25 users with different habits, rent and income → Advisor & Analysis models.
- **Intent phrases:** 156 template-generated training phrases; 40 hand-written unseen test phrases.
- **Speech:** 24 synthetic clips (espeak-ng, UK + US voices) of 12 questions.
- **Initiation:** upload a CSV / Use demo, type a question, or speak → Orchestrator. **Outputs:** reviewed
  categories, trends, unusual items, forecast, limit status, suggested limits, overspend risk, safe-to-spend,
  affordability verdict, advice, stored trace.

### 3.3 Pre-processing, training, testing, validation (10)
- **Leakage removed:** 69.1% of raw rows were exact duplicates (1,389,529 unique pairs). De-duplicated BEFORE
  splitting; 2,485 contradictory descriptions dropped → 1,384,559 rows. Text: lower-case, digits → `0`, punctuation removed.
- **Categoriser:** stratified 300k sample, **70/15/15** (210k/45k/45k). Validation macro-F1: Complement NB 0.9827,
  Linear SVC 0.9865, LR 0.9863. External set: 0.41 before adaptation. Adaptation with 2,574 labelled real-format
  rows (weight 5), tested on the untouched 6,006: learning curve 0 → 0.41, 429 → 0.65, 858 → 0.78, 1,716 → 0.95,
  2,574 → 0.97. Deployed refit (1.7.2): test 0.987, external 0.969. Confidence ≥ 0.70 covers 95% of rows at 98.4% accuracy.
- **Advisor models:** time split on the demo ledger — train months 1–12, validation 13–18, test 19–24.
- **Analysis models:** split **by user** — train users 00–14, validation 15–19, test 20–24 (never seen). Limit
  rows 2,424 / 807 / 810; early-warning rows 7,900 / 2,560 / 2,677 (check-ins on day 0, 7, 14, 21; 27% positive).
  Trained on typical spending (one-offs removed, as the Advisor agent does at run time).
- **Metrics:** accuracy, macro-F1, confusion matrices, precision/recall/F1, ROC-AUC, Brier, pinball loss, coverage,
  MAE/MAPE, word error rate, numeric faithfulness, sentences failing checks, Flesch reading ease, latency.

## 4. Use case with evidence (20 marks)

**Use case 1 — "Review my November spending"** (demo statement, 76 rows; `results/use_case_trace.md`):

| Step | Agent | Processing | Output |
|---|---|---|---|
| 0 | Orchestrator | trained classifier → `review_month` (0.98) | plan: Ingestion → Advisor → Analysis → Budget |
| 1 | Ingestion | fuzzy dedup; merchant memory + model | 75 rows, 1 duplicate removed, 70 by memory / 5 by model, 0 to review |
| 2 | Advisor | trends, Isolation Forest, Holt-Winters | 3 unusual items (= the 3 planted, no false alarms); December forecast |
| 3 | Analysis | rules + 2 trained models | Shopping 115% of limit, suggested limits, overspend risks, 10 alerts, safe to spend £316.96 |
| 4 | Budget | facts → LLM rewrites → checks | 7 sentences; rewrites that fail checks replaced by the original fact |

**Use case 2 — "Can I afford a £150 jacket?"** (typed or spoken): intent `can_i_afford` (0.97), £150 extracted,
verdict "comfortable", safe-to-spend £317 → £167, goal status sentences.

**UI screenshots** (`results/ui/`): 01 Overview (agent relay, safe-to-spend receipt, limits chart, alerts, advice) ·
02 Statement review (editable categories, confidence, "decided by" memory/model, save corrections) · 03 Trends &
forecast · 04 Goals & limits (+ suggested limits and overspend risk) · 05 Ask (chat + voice) · 06 Agent trace
(every step, LLM rewrite log) · 07 Data store (SQLite tables) · 08 Model performance.

**External interactions:** Hugging Face (Parquet datasets, model weights — downloaded once); local Transformers
models (input: chat messages / 16 kHz audio; output: text); CSV upload (UTF-8); SQLite (SQL tables, JSON traces).

## Results summary (baseline vs APFI)

| Component | Metric | Baseline | APFI |
|---|---|---|---|
| Categoriser, in-domain test | macro-F1 | 0.30 | **0.987** |
| Categoriser, real-format bank text | macro-F1 | 0.36 | **0.97** |
| Categorisation of the user's own statements (6 months) | accuracy | 0.84 keywords / 0.66 model only | **0.996** (model + memory) |
| Duplicates | F1 · £ overstated in 6 months | 0.00 · £111.92 | **1.00 · £0.00** |
| Unusual spending | F1 | 0.46 | **0.80** |
| Monthly forecast | MAPE | 25.4% | **18.1%** (104.8% without anomaly screening) |
| Suggested limit (unseen users) | pinball loss · coverage (target 0.85) | 11.6 · 0.70 | **9.11 · 0.851** |
| Overspend early warning (unseen users) | ROC-AUC · F1 | 0.61 · 0.45 | **0.85 · 0.64** |
| Routing (40 unseen phrases) | accuracy | 0.375 keywords; 0.375 LLM alone; 0.90 classifier | **0.95** hybrid (LLM used for 5/40) |
| Advice (15 scenarios, 60 sentences) | sentences changing meaning per answer | 3.3 (unchecked LLM) | **0** (checked; 10/60 rewrites accepted) |
| Voice (24 clips) | WER · routing · amount | — | **12% · 100% · 100%** |

See `results/llm_metrics.json` for the advice evaluation (acceptance rate of LLM rewrites and rejection reasons).

**Limitations (state them):** the Hugging Face categorisation data is clean and template-like (hence 0.99
in-domain); duplicates, anomalies, limits and early warnings are evaluated on synthetic users; merchant memory
benefits from repeated merchants; weekly per-category forecasts are noisy; the 0.5B LLM is too small to route or
write reliably on its own — most of its rewrites are rejected by the checks, so its value is mainly fluency where
it passes; speech was tested on synthetic voices, not real accents or background noise; LLM advice takes ~15–30 s on CPU.

## 5. Conclusions and ethics (5 marks)

- **Legal:** UK GDPR — bank data is personal data; data minimisation (date/description/amount only), all
  processing and both AI models run locally, nothing is sent to a third party; SQLite file stays on the device.
  Not regulated financial advice (FCA) — decision support only, no investment recommendations.
- **Social:** risk of over-reliance; anxiety from alerts (neutral tone, "if it was a one-off, no action needed");
  voice input helps accessibility.
- **Ethical:** category bias (5 countries; Shopping & Retail weakest at F1 0.91 on real text); LLM hallucination
  controlled by per-sentence verification; transparency via the agent trace, "decided by" column and stored runs;
  the user can override every category and limit.

**Reference starting points (verify in Google Scholar, Harvard style):**
- Yu, Y. et al. (2024) FinMem: a performance-enhanced LLM trading agent with layered memory and character design (Week 8 reading).
- Sapkota, R., Roumeliotis, K.I. and Karkee, M. (2025) AI agents vs. agentic AI: a conceptual taxonomy, applications and challenges (Week 2 reading).
- Qwen Team (2024) Qwen2.5 technical report. arXiv:2412.15115.
- Radford, A. et al. (2023) 'Robust speech recognition via large-scale weak supervision', ICML (Whisper).
- Hyndman, R.J. and Athanasopoulos, G. (2021) Forecasting: principles and practice. 3rd edn. OTexts.
- Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation forest', ICDM (foundational; pair with a recent survey).
- Add 2–3 recent papers on transaction categorisation and on hallucination detection / faithfulness in LLMs.
