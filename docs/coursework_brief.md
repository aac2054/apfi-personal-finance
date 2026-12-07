# CN7050 coursework brief — summary and mapping

Source: "CN7050 Coursework Guidelines 26-27" on Moodle (module leader Dr Azhar Mahmood).
Read on 28 Nov 2026.

## Key facts

- Individual assignment, 1 of 1, worth **60%** of the module.
- Task: design, implement and report an intelligent system using an **agentic AI** approach,
  for a workflow in an application area of your choice ("any other application workflow of your interest" is allowed).
- Due **Wednesday 16 December 2026** via Turnitin. No late submission.
- File name: `[Your Id-Name]`. Cover page with student ID, name, project title. Numbered pages.
- Similarity: 50%+ = fail; 20–49% = 20% mark deduction and resubmit; under 20% fine if cited.
- Harvard referencing, citations from the last 5 years.
- Datasets: any relevant dataset with enough instances to train each agent's task (Kaggle, MATLAB, UCI suggested).
- Other module marks: online courses 10%, lab tutorials 15%, presentation 15% (15 min, in person, Week 11 or 12).

## Marking scheme (60 marks) and where APFI covers it

| Section | Marks | What we deliver |
|---|---|---|
| **1. Application & workflow** | 5 | |
| Introduction and motivation | 1 | Personal finance stress, budgeting apps are rule-based |
| Workflow explanation with diagram | 3 | Orchestrator + 4 agents diagram (updated version of the submitted one) |
| Objectives | 1 | 4 objectives (see plan.md) |
| **2. AI technologies & literature** | 10 | |
| 2–3 similar systems | 2 | e.g. Mint/Emma-style budgeting apps, Plaid categorisation, FinMem (Week 8 reading) |
| Innovative approach from literature | 4 | Hybrid ML + rules + grounded LLM; human-in-the-loop DSS |
| Justify AI methods/tools | 4 | TF-IDF+LR vs DistilBERT, Isolation Forest, Prophet/SARIMA, LLM, Python/Colab/Streamlit |
| **3. Simulation & development setup** | 20 | |
| Environments, parameters, input formats/templates per agent | 5 | Colab GPU, library versions, JSON schema per agent |
| Agent task distribution, roles, datasets, trigger, outputs | 5 | Agent table + trigger routes |
| Preprocessing/encoding, training/testing/validation, split ratios, metrics | 10 | 70/15/15 splits, macro-F1, precision/recall, MAPE |
| **4. Use case with evidence** | 20 | |
| Step-by-step run, screenshot of every agent's input/processing/output | 10 | "Review my November" end-to-end run with trace log |
| UI screenshots + external interfaces (APIs, formats) | 10 | Streamlit screens; OpenAI API + Hugging Face I/O formats |
| **5. Conclusions & references** | 5 | |
| Social, legal, ethical issues + findings | 3 | UK GDPR, not regulated financial advice, bias, over-reliance |
| Harvard in-text citations, recent | 2 | Zotero/Mendeley |

**Note:** use-case evidence and setup together are 40 of 60 marks. Screenshots of each agent's
output and clear training/testing details matter more than a polished product.
