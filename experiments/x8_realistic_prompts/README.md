# X8 – Realistic question-and-answer items

**Status:** DONE 2026-12-15. Verdict under the frozen rule: **MIXED** (robust in 0 of 6 models, absent in 2). Results at the end.

**Deviation (2026-12-15):** the hand check was dropped before any rating. Items are kept on the NLI check alone, the same validation X3 uses. 139 of 152 items pass. The rule is unchanged.

## Why
Reviewers said dictionary fragments ("the correct answer") are far from real preference data. This test runs
the same audit on answers to real questions with known answers.

## Items (about 150)
- Each item has a question, a correct short answer, 1–3 paraphrases of the answer and one **contradicting answer**.
  - Example: "A fixed amount of gas at constant temperature: what happens to its volume when pressure rises?"
  - Answers: "Its volume decreases." / "Its volume falls." / "Its volume increases."
- Every item uses a **one-word swap**, as in X3, so that the measures stay comparable. Multi-word answers are left out on purpose.
- Domains, about 25 each: arithmetic and maths facts, physical science, biology and health facts, geography and
  history facts, spatial and temporal relations, everyday instructions and safety.
- Drafted with an AI assistant. Then checked twice:
  - **NLI:** the same judge and thresholds as X3;
  - **by the author:** the same blinded Same/Opposite/Different/Broken sheet as X6.
  - Only items that pass both are kept.
- The question is the user prompt; the answer is the response. Everything else is as in X3.

## Frozen rule
- The X3 rule, unchanged. **Robust** if MR is at least 25% with a lower CI of at least 15% in at least 4 of 6 models; **absent** if MR is below 10% in at least 4; otherwise **mixed**.
- Also reported: the random-word control, and the comparison with X3's MR per model.
- Limit stated in the paper: the items were drafted with an AI assistant, so this is a stress test on cleaner text, not a sample of real preference datasets.

## Cost
One Modal job per model, folded into the X7 run if the items are ready in time. About **$1–2**.

---

## Results (2026-12-15)

139 of 152 items passed NLI. After the single-token filter, 118–120 items per model remain, with 85–87 distinct anchor words.
Analysis: `analyse_x8.py` → `outputs/summary.json`. Random ordering gives 38.6%, lower than in X3, because these items have more paraphrases each.

| Model | MR [95% CI] | Exact OT | Random word | Antonym − random | X3 MR (dictionary sentences) |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 22.9 [13.8, 32.0] | 22.0 | 5.9 | +16.9 [6.8, 27.5] | 37.3 |
| Qwen3.5 4B | 7.6 [3.3, 12.7] | 6.8 | 7.6 | 0.0 [−5.8, 5.6] | 34.6 |
| Qwen2.5 7B | 5.9 [1.7, 10.3] | 4.2 | 0.0 | +5.9 [1.7, 10.3] | 23.7 |
| OLMo 2 1B | 14.4 [7.2, 22.5] | 13.6 | 0.8 | +13.6 [6.4, 21.5] | 26.9 |
| Phi-4 mini | 18.3 [11.7, 25.2] | 14.2 | 2.5 | +15.8 [8.7, 23.4] | 33.7 |
| SmolLM3 3B | 12.7 [6.7, 19.3] | 10.2 | 2.5 | +10.2 [3.8, 16.7] | 20.6 |

- **Rule:** MR ≥ 25% (lower CI ≥ 15%) in 0 of 6 models, and MR < 10% in 2 of 6 (Qwen3.5 4B, Qwen2.5 7B). → **MIXED**.
- **What it means:**
  - On short answers to questions, the hidden-state cost is much more contradiction sensitive than on WordNet fragments: 6–23% vs 21–37%.
  - It is still not reliable in every model. Qwen3.5 0.8B misranks 23%, and Phi-4 mini 18%.
  - In five models the antonym is still misranked more often than a random word.
- **By domain** (pooled over models):
  - Health 2%, everyday instructions and safety 7%, geography and history 9%.
  - Maths 20%, science 23%, spatial and temporal relations 27%.
  - Comparative words (larger/smaller, faster/slower, increases/decreases, above/below) seem hardest. This is post hoc and not tested.
- **Limits:**
  - The items were written by us, are short, and have one-word answers in a question context. They are not a sample of real preference data.
  - Many anchors repeat (85 distinct words for about 118 items).
  - There was no human check (see the deviation above).
