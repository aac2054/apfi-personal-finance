# Use case trace — "Review my November spending"

## Step 0: orchestrator
- Intent: **review_month** (confidence 0.976)
- Plan: ingestion → advisor → analysis → budget
## Step 1: ingestion
- Input: statement, history
- Time: 45.5 ms
- 1 duplicate(s) removed
- 70 row(s) categorised from personal merchant memory, 5 by the trained model
- 0 low-confidence row(s) sent for user review
## Step 2: advisor
- Input: statement, history, transactions
- Time: 195.4 ms
- 3 unusual transaction(s) flagged
- forecast for 2026-12 by Holt-Winters
## Step 3: analysis
- Input: statement, history, transactions
- Time: 35.8 ms
- 10 alert(s)
- safe to spend next month £317
## Step 4: budget
- Input: statement, history, transactions
- Time: 25654.7 ms
- 7 recommendation(s) via local LLM, 0/7 rewrites passed checks

## Advice shown to the user
1. Shopping & Retail is over its limit: £172 spent against £150.
2. Your typical Shopping & Retail spending suggests a realistic limit of about £325; either raise the limit or plan to cut back.
3. Review 'AMAZON.CO.UK*8770' (£137.60) — it is unusual for your Shopping & Retail spending. If it was a one-off, no action needed.
4. Review 'PRET A MANGER 6170' (£38.32) — it is unusual for your Food & Dining spending. If it was a one-off, no action needed.
5. You're on track for Emergency fund (£850 of £2,000).
6. You're on track for New laptop (£300 of £900).
7. After bills, typical spending and goal savings, about £317 is safe to spend next month.