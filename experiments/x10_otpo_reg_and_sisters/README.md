# X10 — OTPO at regularization 0.1, and a "related but not opposite" control

**Status:** DONE 2026-12-15. Rules frozen before the run. Verdicts: **OTPO: near-equal weights hold at 0.1** (1 of 6). **Sister control: ANTONYM-SPECIFIC** (6 of 6). Cost about $2–4.
**Data:** X3 validated dictionary sentences, the same six models (bf16, L4, Modal).
**Gemma-2B (WPR):** not run. The repository is gated, and no Hugging Face token with access exists locally or on Modal. Running it needs the author to accept Google's licence and add a read token. We do not use ungated re-uploads.

## Part 1. OTPO at ot_reg = 0.1
OTPO's released Llama-3.2-3B configs set `ot_reg: 0.1`, while X7 used the code default of 1.0 (the 8B configs).
Same recipe as X7 Part B: rejected-side weights at the anchor position, antonym vs the cheapest paraphrase (by the main entropic cost), equal-length variants only, and both the released (t−1) and the edited (t) state. We compute reg 1.0 again in the same run as a reproduction check against X7.
- **Measure:** median ratio of weights, antonym / paraphrase, with an anchor-word bootstrap CI (2,000 resamples, seed 20261214, as X7).
- **Frozen rule:**
  - "Regularization matters": at reg 0.1, the median edited ratio is ≤ 0.95 and its CI excludes 1, in ≥ 4 of 6 models.
  - Otherwise: "near-equal weights hold at 0.1".
  - We also report the released ratio.

## Part 2. Related-but-not-opposite control (WordNet sister terms)
Question: does the cost treat an antonym like any related word (relatedness), or specially?
- **Items:** X3 items whose anchor sense (the WordNet lemma whose antonym list contains the antonym) is a noun or verb. Adjectives and adverbs have no hypernyms in WordNet, so they are excluded.
- **Sister term:** a lemma of another hyponym of the same hypernym. It must not be the anchor, the antonym or one of their synonyms; it must be lowercase and alphabetic. One is chosen per item with seed 20261214, among candidates that are single tokens for the model.
- **Validity:** NLI (same model as X3) must say the sister substitution is *not* a paraphrase (mutual entailment < 0.5 in at least one direction).
- **Measures** on the same items: MR for antonym, sister and random word (each ≤ cheapest paraphrase, main entropic cost), with an anchor-word bootstrap.
- **Frozen rule** (only models with ≥ 30 usable items count):
  - "Relatedness": the sister MR is ≥ the antonym MR − 10 points AND ≥ the random MR + 10 points, in ≥ 4 of the counted models.
  - "Antonym-specific": the sister MR is < the antonym MR − 10 points in ≥ 4.
  - Otherwise: "mixed".
  - If fewer than 4 models have ≥ 30 items: "inconclusive (too few items)".

---

## Results (2026-12-15)

Analysis: `analyse_x10.py` → `outputs/summary.json`. 193 of 214 noun/verb items had an NLI-valid sister term. After the single-token filter, 45–47 items per model.

**Part 1. OTPO.** Median weight ratio, antonym / paraphrase, at the changed word. The reg 1.0 values reproduce X7.

| Model | released, 1.0 | edited, 1.0 | released, 0.1 | edited, 0.1 | paraphrase weight, edited 0.1 |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 1.000 | 0.993 [0.986, 0.999] | 1.000 | 0.975 [0.928, 1.026] | 0.51 |
| Qwen3.5 4B | 1.000 | 0.993 [0.986, 0.999] | 1.000 | 0.954 [0.916, 1.002] | 0.52 |
| Qwen2.5 7B | 1.000 | 0.998 [0.991, 1.003] | 1.008 | 0.983 [0.926, 1.025] | 0.46 |
| OLMo 2 1B | 1.002 | 0.994 [0.984, 1.001] | 1.006 | 0.939 [0.902, 1.004] | 0.49 |
| Phi-4 mini | 1.000 | 0.995 [0.990, 1.003] | 1.000 | 0.981 [0.931, 1.041] | 0.60 |
| SmolLM3 3B | 1.003 | 0.989 [0.983, 0.999] | 1.012 | 0.920 [0.879, 0.988] | 0.52 |

- **Rule:** the edited ratio is ≤ 0.95 with its CI excluding 1 in only 1 of 6 models (SmolLM3). → **Near-equal weights hold at 0.1.**
- At 0.1, the changed word gets about half the average weight (0.46–0.60), but it gets that for the antonym and the paraphrase alike.

**Part 2. Sister terms (same 45–47 items per model).** MR = share where the variant costs no more than the cheapest paraphrase.

| Model | antonym MR | sister MR | random MR |
|---|---|---|---|
| Qwen3.5 0.8B | 51.1 [36.6, 63.8] | 8.9 | 2.2 |
| Qwen3.5 4B | 31.1 [18.2, 42.6] | 6.7 | 2.2 |
| Qwen2.5 7B | 28.9 [13.3, 44.4] | 8.9 | 2.2 |
| OLMo 2 1B | 37.8 [23.8, 51.0] | 8.9 | 4.4 |
| Phi-4 mini | 40.4 [23.7, 56.1] | 12.8 | 8.5 |
| SmolLM3 3B | 22.2 [9.5, 36.4] | 4.4 | 4.4 |

- **Rule:** the sister MR is more than 10 points below the antonym MR in 6 of 6 models. → **Antonym-specific.**
- In these models, the cost treats antonyms as closer than WordNet sister terms, which behave almost like random words. So the effect is not explained by WordNet relatedness in general.
- **Limits:**
  - The test covers only noun and verb anchors (about 45 items per model).
  - Sister terms vary in how closely related they are, and some are rare words, such as *systemise*.
  - We did not measure relatedness directly.
