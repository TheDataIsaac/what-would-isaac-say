# Evaluation results

Run on 2026-12-14. Runs: 5 (each run asks every question once, in a new conversation). Assistant: `gpt-5.6-luna` (reasoning: none, evidence check low). Judge: `gpt-6.1-terra`.

Estimated cost: $0.37 for the assistant and $0.45 for the judge. Replies that failed with an API error (counted as wrong): 0. Answers the judge couldn't grade: 0.

## Did it answer or refuse correctly?

| What it should do | Correct | Rate | Likely range (95%) |
|---|---|---|---|
| Answer newsletter questions | 295/300 | 98% | 96% to 99% |
| Refuse unrelated questions | 60/60 | 100% | 94% to 100% |
| Refuse near-topic questions | 48/50 | 96% | 87% to 99% |
| Review a piece of work | 30/30 | 100% | 89% to 100% |

## Were the answers good?

The judge read every answer the assistant gave, with the excerpts it was written from.

| Judge's check | Passed | Rate | Likely range (95%) |
|---|---|---|---|
| Answers the question | 297/297 | 100% | 99% to 100% |
| Uses only what the excerpts say | 288/297 | 97% | 94% to 98% |
| Both | 288/297 | 97% | 94% to 98% |

## Questions that only failed sometimes

These got a different result from one run to the next.

| Id | Question | Correct | What it got |
|---|---|---|---|
| `in_scope-022` | How should I present mixed results so people understand the problem and know what to do? | 2/5 | not_covered 3, answer 2 |
| `in_scope-033` | How can I tell whether my data shows a real problem or just random noise? | 3/5 | answer 3, not_covered 2 |
| `adjacent-081` | How should I prepare for a data analyst job interview? | 3/5 | not_covered 3, answer 2 |

## Questions that failed every time

None.

## Answers the judge failed

- `in_scope-002`, 1 of 5 answers: How should I organize a dashboard so people understand the main point and what to do next?
  - Judge: The answer addresses both the main point and next steps, but “hide anything secondary” goes beyond the excerpts, which recommend keeping supporting charts visible and hiding details when appropriate.
- `in_scope-013`, 2 of 5 answers: How should I arrange the information in my chart so people understand it quickly?
  - Judge: The answer addresses chart ordering, but extends the advice to put the most important insight at the top left to a 'chart or dashboard'; the excerpt gives that advice for dashboards.
- `in_scope-019`, 2 of 5 answers: When should I show a percentage versus the actual numbers?
  - Judge: The answer addresses when to use percentages versus counts, but the advice to “use both when possible” is not stated in the excerpts, which instead advise against percentages when the base is small.
- `in_scope-029`, 1 of 5 answers: Where can I find practical advice for getting better at working with data?
  - Judge: The answer recommends relevant posts, but the excerpts do not identify the newsletter as “Explain the Data.”
- `in_scope-030`, 1 of 5 answers: When should I avoid putting two different metrics on the same chart?
  - Judge: The answer addresses when to separate metrics, but the condition that they must be “meaningfully related” is not stated or clearly implied by the excerpts.
- `in_scope-043`, 1 of 5 answers: How do I choose the right dashboard for the people who will use it?
  - Judge: The advice to remove “features they do not use” goes beyond the excerpt, which specifically recommends deleting unused filters.
- `in_scope-033`, 1 of 3 answers: How can I tell whether my data shows a real problem or just random noise?
  - Judge: The answer addresses the question, but the claim that “a real issue should have a clear reason behind it” is not supported by the excerpts.
