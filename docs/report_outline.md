# CN7050 report outline — structure and evidence (you write the text)

UEL rules (Module Handbook, "Use of Generative AI"): you are the author. AI may help with research, structure and
sentence-level rewording, **not** whole paragraphs. Keep this chat as your AI-use record. This file therefore gives
only structure, evidence and questions to answer — the prose is yours.

Submission: Turnitin, Wed 16 Dec 2026, no late submission. File name `[Your ID-Name]`. Cover page (student ID, name,
project title), numbered pages, Harvard references (last 5 years). Similarity must stay under 20%.

---

## Cover page
Student ID · Name · Title: *Adaptive Personal Finance Intelligence (APFI): a multi-agent decision support system for
personal budgeting* · Module CN7050 · Module leader Dr Azhar Mahmood · Date.

## 1. Application and workflow selection (5 marks)

| Part | Marks | Answer these questions in your own words | Evidence |
|---|---|---|---|
| 1.1 Introduction & motivation | 1 | Why is budgeting hard for students/workers? What do rule-based apps get wrong? Why agents? | Baseline numbers: keywords leave 52% uncategorised; "> £100" rule catches 29% of unusual spend |
| 1.2 Workflow + diagram | 3 | What comes in, what each agent does, what goes out, how the Orchestrator chooses a route | **Figure 1** `docs/workflow.png` (source `docs/workflow.mmd`); route table (record / review_month / can_i_afford / goal_status) |
| 1.3 Objectives | 1 | 3–4 *measurable* goals | Suggested targets you can phrase yourself: categorisation macro-F1 ≥ 0.90 on real-format text; unusual-spend F1 ≥ 0.75; limits that hold ~85% of months; zero advice sentences that misstate a number or meaning |

## 2. Selection of AI technologies (10 marks)

| Part | Marks | Questions | Evidence / sources to read and cite |
|---|---|---|---|
| 2.1 Similar systems (name, year, method) | 2 | Which 2–3 systems/papers are closest? What did they use? | FinMem (Yu et al., 2024 — Week 8 reading, layered memory); Sapkota et al. (2025) agent taxonomy (Week 2); a commercial budgeting app's categorisation (e.g. Emma/Monzo — find a dated source); a 2021–2025 paper on bank-transaction categorisation (search Google Scholar) |
| 2.2 Innovative approach | 4 | What is new vs those systems? | Hybrid: supervised + unsupervised + quantile models + small local LLM, all offline; per-sentence verification of LLM advice; merchant memory + corrections loop; split-by-user evaluation |
| 2.3 Methods & tools with justification | 4 | Why each method over alternatives? | Table "Justification of methods" in `docs/results_for_report.md` (LR vs SVC vs NB; Isolation Forest vs rules; Holt-Winters vs GBR; quantile GBR; GBC vs LR AUC 0.84 vs 0.76) |

## 3. Simulation and development setup (20 marks)

| Part | Marks | Evidence |
|---|---|---|
| 3.1 Environments, parameters, input formats/templates | 5 | Python 3.13, scikit-learn 1.7.2, statsmodels, RapidFuzz, PyTorch/Transformers (CPU), Streamlit, SQLite, Colab; key hyper-parameters; per-agent input table + JSON profile template (`data/user_profile.json`) and CSV template (`data/synthetic/demo_statement_nov2026.csv`) |
| 3.2 Agent tasks, datasets, initiation, outputs | 5 | Agent table (chart box → implementation → learned component); datasets with sizes and licences (`data/README.md`); trigger = upload/Use demo/question/voice |
| 3.3 Pre-processing, training/testing/validation, metrics | 10 | Leakage removal (69.1% duplicates); 70/15/15 split; time split (Advisor); split by user (Analysis); learning curve; metric list. **Figures:** `results/confusion_test.png`, `results/confusion_external.png`, `results/forecast_food.png`, `results/overspend_warning_f1.png`. **Table:** baseline vs APFI (results summary) |

Questions to answer: why de-duplicate *before* splitting? Why split Analysis data by user? Why did Holt-Winters
beat gradient boosting? Why is 0.987 in-domain not the real story (0.41 → 0.97 on real-format text)?

## 4. Use case with evidence (20 marks)

| Part | Marks | Evidence |
|---|---|---|
| 4.1 Step-by-step run with screenshots | 10 | `results/use_case_trace.md` (Orchestrator → Ingestion → Advisor → Analysis → Budget, with inputs, timings, outputs). Screenshots: `results/ui/06_agent.png` (trace), `02_statement.png` (Ingestion), `03_trends.png` (Advisor), `04_goals.png` (Analysis), `01_overview.png` (Budget advice) |
| 4.2 UI and external interaction | 10 | `results/ui/01…08`; Ask page with voice (`05_ask.png`); Data store (`07_data.png`); external interfaces: Hugging Face downloads, local Transformers models (chat messages in / text out; 16 kHz audio in / text out), CSV upload, SQLite tables + JSON traces |

Take fresh screenshots on your own laptop as well (Use demo → each page; Ask → "Can I afford a £150 jacket?").

## 5. Conclusions and references (5 marks)

| Part | Marks | Questions | Evidence |
|---|---|---|---|
| 5.1 Social, legal, ethical issues + findings | 3 | UK GDPR, FCA (not regulated advice), over-reliance, bias, LLM hallucination control, transparency | Week 11 lecture "Ethical AI & Governance"; limitations list in `docs/results_for_report.md` |
| 5.2 Harvard references | 2 | ≥ 8–10 sources, mostly 2021–2026 | Starting list in `docs/results_for_report.md` — verify every entry in Google Scholar |

## Appendix (not marked, but useful)
GitHub repository link · how to run (`run_apfi.bat`) · AI-use statement (what you used AI for, per UEL policy).
