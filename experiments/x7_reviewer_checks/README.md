# X7 – Checks the reviewers asked for (one Modal run)

**Status:** DONE 2026-12-15 (approved: "yes, approved, go ahead with X7 and X8"; rules frozen before the run). Results at the end.

## Why
Eight reviews (six internal, two external) asked the same few questions that our data can't yet answer:
1. Does the **transport step** matter, or would a simple distance give the same answer?
2. Would **cosine** distance instead of Euclidean change the result?
3. Is OTPO's equal weighting just a result of **which position** its code reads?
4. Does **PLOT's** norm cost misrank antonyms on our data, not only in theory?
5. Does the **WPR** finding hold beyond one or three quantized models?

## Data and models
- The same validated sentence items and the same six bf16 models as X3. No new NLI run.
- New in this run: we save the cost to **every** validated paraphrase, not only the cheapest one. That allows
  the pairwise measure and the X6 label correction.
- Seeds and CIs are as in X3 (1,000 bootstrap resamples over anchor words, seed 20261214).

## Part A – simple distances vs transport (all on the same items)
For each item, the antonym edit is compared with every paraphrase edit using:

| # | Measure | What it isolates |
|---|---|---|
| A1 | Input-embedding Euclidean distance between the two words | Word geometry with no context |
| A2 | Input-embedding cosine distance between the two words | Same, angle only |
| A3 | Last-layer hidden-state distance at the edited position | The edited word in context |
| A4 | Mean of position-by-position distances over the response | Context, with no re-matching |
| A5 | Cosine distance between mean-pooled response states | A standard sentence-level baseline |
| A6 | Exact OT, Euclidean (as in X3), plus the plan's diagonal mass | Transport, no smoothing |
| A7 | Entropic OT, Euclidean (as in X3; the reported quantity is ⟨Γ, C⟩ at the regularised plan) | The paper's main measure |
| A8 | Entropic and exact OT with a **cosine** ground cost | The cosine question |

For each measure: the misranking rate (MR), the pairwise MR (the share of paraphrases the antonym beats or ties),
the chance level, which is the mean of 1/(k+1), and the paired agreement with A7.

**Frozen rules:**
- **Transport question** (A4 vs A6):
  - "Transport adds little" if the two MRs differ by at most 5 points and agree on at least 85% of items in at least 4 of 6 models.
  - "Transport matters" if they differ by more than 5 points with a paired CI excluding 0 in at least 4 models.
  - Otherwise "mixed".
- **Cosine question** (A8, entropic), using the X3 rule unchanged:
  - "Holds under cosine" if MR is at least 25% with a lower CI of at least 15% in at least 4 of 6 models.
  - "Absent under cosine" if MR is below 10% in at least 4.
  - Otherwise "mixed".
  - The frequency-mismatch subset (the 40% pattern) is reported under both costs as a descriptive result only.
- Edit position is descriptive only: MR by the third of the response in which the edit sits, and by the number of tokens after it.

## Part B – OTPO position test
OTPO's released code weights token t using the hidden state at t−1, which is identical for the two edits.
We compute OTPO's weights (released recipe, same settings as X3) in three variants:
- **released** (state at t−1);
- **edited** (state at t);
- **suffix** (the mean weight of tokens after the edit).

We report the median antonym/paraphrase weight ratio with a CI for each variant.

**Frozen rule:** "position explains equal weighting" if the released-variant ratio CI contains 1, and the edited-variant
ratio CI excludes 1 in at least 4 of 6 models. Any direction counts, and the paper reports which direction.
These are diagnostic changes to OTPO, not OTPO itself, and the paper says so.

## Part C – PLOT's published cost on our items
Cost = |‖e_anchor‖ − ‖e_word‖| using each model's input embeddings. MR as in X3 (antonym gap ≤ smallest paraphrase gap).
We also report the output-embedding version, since PLOT does not say which table it uses.
**Descriptive only:** compared with the chance level and with A1. This evaluates the published cost, not PLOT training.

## Part D – WPR on all six bf16 models
- **D1 – neighbourhood:** X1's test (k₁ = 512 nearest tokens in the input-embedding table, two-way links) on all six models.
  It uses X1's WordNet triples, filtered to single tokens per model.
  - Antonym, synonym and random admission rates, with paired CIs for antonym − synonym.
  - Median ranks, and admission at k = 64, 128, 256, 512, 1024.
- **D2 – ε test:** X1b's test (WPR's code verbatim, matched neighbour/far moves) on all six models.
  - ε values: 0.01, 0.03, 0.1, 0.3, 1.0, with 10 and 50 Sinkhorn iterations at the default ε.
  - Reported: the mean, the median, the share of exactly-zero discounts and the full distribution. This replaces the median-only result.
- **Frozen rules:**
  - D1 uses X1's rule per model.
  - D2 uses X1b's rule per model, applied to the median *and* the mean.
  - Overall: "default ε mutes geometry" if the X1b rule holds in at least 4 of 6 models; "geometry active" if it fails at ε = 0.01 in at least 4; otherwise "mixed".
- **Not included:** Gemma-2B, WPR's own model, because it needs a licence click on Hugging Face. The paper says so.

## Cost and time
- Six parallel L4 jobs (A10G for the 7B) for Parts A–C, about 30–45 minutes, about **$3–5**.
- Part D needs one more job per model, about **$1–2**.
- Total: **under $8**.

---

## Results (2026-12-15)

Run on Modal: six models, Parts A–D, no failures. Analysis: `analyse_x7.py` → `outputs/summary.json`, `outputs/analysis_log.txt`.
Frequency bands: `outputs/frequency_bands.json`, computed by a scratch script that reuses X5's token-ID measure.

**Reproduction check.**
- A7 reproduces X3's per-item verdict for 100% of items in five models and 99.2% in SmolLM3. The misranking rates are identical.
- Costs differ from X3 by at most 0.5% relative, because bf16 GPU kernels are not bit-deterministic between runs.

### Part A – frozen verdicts: **TRANSPORT ADDS LITTLE** (6 of 6) and **HOLDS UNDER COSINE** (4 of 6)

Misranking rate (%) per model. Chance is 48% in every model.

| Measure | Qwen3.5 0.8B | Qwen3.5 4B | Qwen2.5 7B | OLMo 2 1B | Phi-4 mini | SmolLM3 3B |
|---|---|---|---|---|---|---|
| A1 input embedding, Euclidean | 42.7 | 41.9 | 44.3 | 43.1 | 31.0 | 36.4 |
| A2 input embedding, cosine | 41.2 | 41.2 | 51.0 | 36.8 | 28.7 | 32.0 |
| A3 edited-token hidden state | 42.7 | 38.8 | 37.2 | 37.9 | 44.1 | 33.2 |
| A4 position-aligned mean | 40.0 | 33.5 | 19.8 | 30.4 | 36.4 | 19.4 |
| A5 mean-pooled cosine | 37.3 | 33.8 | 21.3 | 29.6 | 40.6 | 21.7 |
| A6 exact OT | 40.0 | 33.5 | 19.8 | 30.4 | 36.4 | 19.4 |
| **A7 entropic OT (paper)** | **37.3** | **34.6** | **23.7** | **26.9** | **33.7** | **20.6** |
| A8 entropic OT, cosine cost | 41.9 | 34.2 | 22.9 | 34.4 | 40.2 | 22.9 |
| C PLOT norm gap (input table) | 49.2 | 49.6 | 37.2 | 47.4 | 61.3 | 52.2 |
| C PLOT norm gap (output table) | 49.2 | 49.6 | 47.4 | 47.8 | 61.3 | 52.2 |

- **Transport.**
  - Exact OT (A6) gives *exactly* the position-aligned mean (A4) in every model: 100% agreement.
  - The exact plan puts all its mass on the diagonal for 97–100% of edits.
  - With a one-word edit, OT matches each token to itself. The transport step adds nothing over comparing the two sentences position by position.
  - Entropic smoothing (A7) moves the rate by a few points at most.
- **Cosine.**
  - The cosine ground cost gives 23–42%: similar to Euclidean, slightly higher in four models.
  - It does **not** remove the frequency-mismatch pattern; it strengthens it. Pooled over models, the A7 → A8 rates are:
    - paraphrase much commoner: 39.3% → 48.7%;
    - matched: 23.5% → 24.7%;
    - paraphrase much rarer: 28.8% → 30.1%.
  - So the 40% pattern is not a Euclidean norm artefact.
- **Context helps.** Static input-embedding distances (A1, A2) sit at 29–51%, close to chance. Sentence-level measures (A4–A8) are lower, at 19–42%.
- **Pairwise MR** (A7; the share of paraphrases the antonym beats or ties): 40.0, 37.9, 25.6, 29.7, 36.7, 22.2, against a chance level of 50.
- **Edit position (descriptive).**
  - Misranking is lowest when the edit is early in the response (14–30%) and highest when it is late (25–42%).
  - It is lowest when 5 or more tokens follow the edit (9–31%).
  - Early edits change more of the following hidden states, so the antonym's effect has more room to show.

### Part B – OTPO: frozen verdict **NOT SHOWN** (3 of 6; needed 4)

Median weight ratio, antonym ÷ paraphrase, with 95% CI:

| Model | Released (state at t−1) | Edited (state at t) | Suffix after the edit |
|---|---|---|---|
| Qwen3.5 0.8B | 1.000 [1.000, 1.002] | 0.993 [0.988, 0.998] | 0.995 [0.992, 0.998] |
| Qwen3.5 4B | 1.000 [1.000, 1.001] | 0.993 [0.986, 0.999] | 0.996 [0.991, 1.000] |
| Qwen2.5 7B | 1.001 [1.000, 1.003] | 0.998 [0.991, 1.003] | 0.991 [0.987, 0.994] |
| OLMo 2 1B | 1.002 [1.000, 1.005] | 0.994 [0.984, 1.000] | 0.992 [0.988, 0.994] |
| Phi-4 mini | 1.000 [1.000, 1.002] | 0.995 [0.990, 1.003] | 0.996 [0.993, 0.998] |
| SmolLM3 3B | 1.003 [1.000, 1.006] | 0.989 [0.983, 0.999] | 0.990 [0.987, 0.993] |

- The released weights are equal by construction.
- Reading the edited position gives the antonym 0.2–1.1% *less* weight than the paraphrase. The CI excludes 1 in only 3 of 6 models.
- So the rule is not met. Whichever position is read, OTPO's weights hardly separate the two edits: differences are about 1%.

### Part C – PLOT

- PLOT's norm-gap cost misranks 37–61% of items, around the 48% chance level, with both embedding tables.
- On our items it carries no information about antonym versus paraphrase.
- This evaluates the published cost, not PLOT's training.

### Part D – WPR: frozen verdict **DEFAULT ε MUTES GEOMETRY** (6 of 6 on both the median and the mean)

- **D2, ε test.**
  - At ε = 0.01, the geometry discount is exactly zero for 89–100% of matched pairs, with a mean of −0.001 to 0.000 in every model.
  - Running 50 Sinkhorn iterations instead of 10 barely changes this. The largest effect is in Qwen3.5 0.8B, where the mean rises to 0.016 and the share of exact zeros falls to 52%.
  - The positive control (ε = 1.0) works in all six models, with median discounts of 0.69–1.26.
  - The ε at which geometry appears depends on the model's embedding scale:
    - ε = 0.03 for the Qwen models (median discount 0.15–0.23, partial);
    - ε = 0.3 for OLMo and SmolLM3;
    - ε = 1.0 for Phi-4.
- **D1, neighbourhood** (X1 rule; met in 3 of 6).

| Model | Antonym admitted (k = 512) | Closest synonym admitted | Random word admitted | X1 rule |
|---|---|---|---|---|
| Qwen3.5 0.8B | 48.5% | 52.6% | 0.0% | met |
| Qwen3.5 4B | 45.2% | 48.8% | 0.0% | met |
| OLMo 2 1B | 40.9% | 48.2% | 1.7% | met |
| SmolLM3 3B | 55.3% | 59.4% | 5.6% | not met (random too high) |
| Phi-4 mini | 80.9% | 84.0% | 10.2% | not met (random too high) |
| Qwen2.5 7B | 0.0% | 1.1% | 0.0% | not met |

  - In five models, antonyms are admitted almost as often as synonyms.
  - In Qwen2.5 7B, neither is admitted: the median rank of both is about 34,000. Its 512-neighbourhoods are not built from related words at all. We did not investigate why.
