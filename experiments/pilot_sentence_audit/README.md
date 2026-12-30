# Pilot 2 – Trap audit of contextual costs (sentence level, OTPO-style)

**Status:** FROZEN. Fixed on 2026-12-12, before any run. Results go under
"Results" without editing the plan; any deviation is listed under "Implementation notes".

## Why this pilot exists

The token-level pilot (`../pilot_trap_audit/`) ended **AMBIGUOUS**. Its pre-registered rule says a
sentence-level pilot decides. This pilot tests the cost OTPO actually uses: distances between
**last-layer hidden states** of tokens *in context*. Context might fix the token-level trap,
because the model "knows" what the sentence means by its last layer, or it might not.

## How OTPO uses the cost, in one paragraph

For a preference pair (chosen response, rejected response), OTPO computes the hidden state of every
token, builds a cost table of distances between chosen tokens and rejected tokens, and solves an
unbalanced OT problem. Tokens that find a cheap partner keep their weight; tokens that don't are
down-weighted. The weights then scale each token's contribution to the DPO loss. **If a
meaning-flipping token finds a cheap partner, OTPO treats it like an unimportant, matched token.**

## Test material (generated automatically, not chosen by us)

Source: **WordNet usage-example sentences** for the anchor words in the token pilot's triples
(anchor, antonym, synonyms). Each sentence must contain the anchor as a whole word,
and must come from the **same word sense (synset)** in which WordNet lists the antonym, so that
"flip" really means the opposite in that sentence.

Feasibility check (word counts only, no model run): WordNet has 2,424 usage sentences containing
one of the 523 anchors, and 458 of them contain an auxiliary verb usable for negation. The
same-sense filter and per-model single-token filter will reduce this; the minimum is below.

From each sentence we build up to three edited versions, all one-word edits of the same sentence:

| Version | Edit | Example ("the water is **safe** to drink") |
|---|---|---|
| Paraphrase (control) | anchor → synonym | the water is **secure** to drink |
| Flip | anchor → antonym | the water is **unsafe** to drink |
| Negation | rule-based "not" after the first *is / are / was / were / can / will / should / do / does* | the water is **not** safe to drink |

- Negation is built only for sentences containing one of those auxiliary words; the rule is
  mechanical, with no hand editing.
- **Strict synonym choice:** every single-token synonym is tried, and the comparison uses the
  paraphrase with the **lowest** cost. This gives the harmless control its best chance, as in the
  token pilot.
- Each sentence is placed as the assistant's reply to a fixed neutral user prompt
  ("Write one sentence."), so hidden states are computed in a chat context, as OTPO does.

## Models and layers

Same three models as the token pilot: Gemma 3 270M (4-bit), Qwen3.5 0.8B (4-bit), Qwen3.5 4B
(8-bit). **Primary layer: last layer** (what OTPO uses). Exploratory: middle layer.

## Measures

All are computed on the original sentence vs each edited version.

- **P1 – Flip trap rate (sentence cost):** the share of sentences where the OT cost to the flip is
  ≤ the OT cost to the best paraphrase. OT cost = entropic OT between the two sets of last-layer
  token states with Euclidean cost and uniform token weights.
- **P2 – Negation trap rate (sentence cost):** the same comparison for negation vs best paraphrase.
- **P3 – Critical-token distance (flips only):** the hidden-state distance between the anchor and
  the antonym in context, vs the anchor and the best synonym. Trap if antonym ≤ synonym.
- **P4 – OTPO weight on the meaning-flipping token (descriptive):** with original = chosen and
  flip = rejected, compute OTPO-style token weights and report the critical token's weight relative
  to the average token (1.0 = average, below 1 = de-emphasized). Reported with a sensitivity sweep
  over the unbalancedness parameter. **Before coding, OTPO's exact weighting formula and
  hyperparameters will be checked against the paper (arXiv 2505.18720);** any gap is documented.
- **Control:** the same measures with a random single-token word substituted for the anchor
  (expected to be clearly *more* costly than a paraphrase).

All rates get 95% bootstrap confidence intervals (1,000 resamples, seed 20261213).

## Decision rule (to be frozen on approval)

Last layer and Euclidean only; this is the primary analysis.

- **GO** (Gap A is worth a full study): P1 **or** P2 ≥ **30%** in at least 2 of 3 models.
- **NO-GO:** P1 **and** P2 < **15%** in all 3 models.
- **AMBIGUOUS** otherwise: then the deciding step is a tiny training run (Stage 0B-style) that
  checks whether OTPO-style weighting changes what the model learns on flip pairs.

P3 and P4 do not enter the rule. They explain *why* (P3) and *whether the trap reaches the
training signal* (P4). For a paper, P4 is the important new bit.

## Minimum sample size

At least **150 sentences** per measure per model. If fewer survive the filters, extra usage
examples are taken from WordNet glosses using the same rules, and the shortfall is reported.

## Known limitations (stated before running)

- One-word edits of dictionary example sentences are short and clean, unlike real model responses.
- The negation rule may produce slightly awkward sentences; we do not fix them by hand.
- WordNet antonyms are meaning flips, not necessarily harmful flips.
- P4 depends on our re-implementation of OTPO's weighting, not the authors' code (unless code is
  public and usable).
- Edit size is matched (one word) for flips and paraphrases, but negation adds a token and the
  others swap one, so P2 compares slightly different edit types.

## Planned files

- `run_pilot2.py` – builds sentence sets, computes P1–P4, writes outputs
- `outputs/summary.json`, `outputs/<model>_sentences.csv`
- `dashboard/data/pilot_sentences.json` → dashboard view `dashboard/pilot2.html`

## Implementation notes (written after the OTPO check, before running)

From the OTPO paper (arXiv 2505.18720, Sections 2.3 and 4; appendix values unverified):
- Cost: M_ij = ‖h_c^i − h_r^j‖₂ on **last-layer** hidden states, response tokens only.
- Plan: unbalanced entropic OT with all-ones marginals, entropic weight ε1 (1.0 for UltraFeedback)
  and marginal-KL weight ε2 = 0.2 (appendix, unverified). Solved with POT.
- Weights: ω_c = (Γ1/|Γ|)·τ and ω_r = (Γᵀ1/|Γ|)·τ with τ = min(|y_c|, |y_r|).
- Code: https://github.com/Mimasss2/OTPO (not used; we re-implement from the equations).

Choices the paper leaves open, fixed here:
- **P4 solver:** POT `sinkhorn_unbalanced`, stabilized method, ε1 = 1.0, ε2 swept over
  {0.2 (paper), 1, 5}. Run on the raw cost (as written in the paper) and, as a sensitivity check,
  on the cost divided by the model's median token distance.
- **P1/P2 OT cost:** balanced entropic OT (POT `sinkhorn2`) with uniform token weights. ε = 0.05 ×
  the model's median token-to-token distance, set once per model, so scale does not depend on the
  sentence. Exact OT (`emd2`) is reported alongside as a robustness check.
- **Hidden states:** the model's final hidden states after the final norm (the input to the output
  head), from the base model.
- **Deviation:** the exploratory middle-layer analysis is dropped. Extracting intermediate layers
  across three architectures needs per-model code and is not part of the decision rule.
- Mechanical filters: the anchor must be lowercase, not the first word, and a single token with a
  leading space. Sentences that already contain "not" or "n't" are skipped for negation.

---

## Results (run 2026-12-12)

**Pre-registered verdict: GO.** P1 (flip trap rate) is above 30% in all three models.

| Model | Sentences | P1 flip trap | P2 "not" trap | P3 word-in-context trap | Random-word control |
|---|---|---|---|---|---|
| Gemma 3 270M | 389 (73 "not") | **39.8%** [35.0, 44.5] | 17.8% [9.6, 27.4] | 39.3% | 26.5% [22.1, 31.4] |
| Qwen3.5 0.8B | 300 (50 "not") | **38.3%** [32.7, 44.0] | 28.0% [16.0, 42.0] | 43.7% | 19.3% [15.0, 24.0] |
| Qwen3.5 4B | 300 (50 "not") | **36.0%** [31.0, 41.7] | 30.0% [18.0, 42.0] | 41.3% | 16.0% [12.3, 20.0] |

Exact OT (robustness check) gives similar P1: 36.0%, 41.3%, 35.0%. P2 drops to 12–18%.

### What this says

1. **Context does not fix the trap.** Even at the last layer, where the model has read the whole
   sentence, swapping a word for its opposite costs no more than the best synonym swap in 36–40% of
   sentences. The 4B model is no better than the smaller ones.
2. **The last layer barely separates any one-word edit.** The median flip costs only ~1% more than
   the best paraphrase (ratio 1.007–1.008); adding "not" costs 2–4% more.
3. **OTPO's weighting cannot tell a flip from a paraphrase (P4).**
   - With distances as the paper writes them ("raw"), the plan keeps mass only on tokens that are
     identical before the edit, so the edited word gets **≈0 weight**, for flips and paraphrases alike.
   - With distances rescaled to a typical size, the edited word gets **≈1.0 (average) weight** in
     both cases.
   - Either way, the one word that carries the preference gets **no special treatment** compared
     with a harmless synonym.

### Important caveats (read before relying on the verdict)

- **The random-word control is high (16–27%).** A random word often costs no more than the best
  WordNet synonym, so the synonym baseline is weak (for example adequate→equal, finish→finishing).
  The flip trap rate beats chance by **12–22 points**, which is real but smaller than at the token
  level. **Design flaw, acknowledged:** the rule should have required beating the random control.
  The verdict stands as pre-registered, but a full study must compare against the control.
- **The negation results are thin:** only 50–73 sentences per model, with wide intervals. Under exact OT, P2 falls below 30%.
- **P4 is our re-implementation.** The collapse to ≈0 under raw distances depends on hidden-state size
  (Gemma's median token distance is ~27,000). OTPO's released code may normalize states or costs;
  **check https://github.com/Mimasss2/OTPO before claiming anything about OTPO itself.**
- Minimal one-word pairs are TD-DPO's setting; typical OTPO pairs differ much more.

### Next steps this suggests

1. Read OTPO's code to confirm how costs are scaled; re-run P4 with the exact implementation.
2. In the full study, use better paraphrase controls (e.g. model-generated or curated paraphrases)
   and always report the margin over a random-word control.
3. Test whether the trap changes what a model learns: the planned tiny training run.

### Update: P4 re-run with OTPO's released code (2026-12-12)

We read OTPO's code (github.com/Mimasss2/OTPO, commit fb909ae, `scripts/otpo_trainer.py`) and re-ran
P4 with its exact recipe (`p4_exact_otpo.py`). The code differs from our first re-implementation in two ways:

1. **The cost is divided by its largest entry** (when that exceeds 1). So the "raw" variant above,
   where the flipped word got ≈0 weight, **is not what OTPO actually does. That claim is withdrawn.**
2. **The state used to weight token t is the state at position t−1**, the one that *predicts* t
   (`last_layer_repr[:, :-1, :]`). The paper describes it as "the hidden state of the t-th token".

Results (300 sentences per model; weight 1.0 = average):

| Model | Setting | Flip word | Synonym word | Words after a flip | Words after a synonym |
|---|---|---|---|---|---|
| Gemma 270M | reg 1.0 (default) | 1.051 | 1.048 | 0.980 | 0.988 |
| Gemma 270M | reg 0.1 (3B configs) | 1.177 | 1.166 | 0.694 | 0.725 |
| Qwen 0.8B | reg 1.0 | 1.054 | 1.047 | 0.970 | 0.972 |
| Qwen 0.8B | reg 0.1 | 1.216 | 1.206 | 0.624 | 0.635 |
| Qwen 4B | reg 1.0 | 1.056 | 1.049 | 0.971 | 0.969 |
| Qwen 4B | reg 0.1 | 1.219 | 1.200 | 0.613 | 0.629 |

What this means:
- **The main P4 conclusion holds:** OTPO gives a flipped word almost exactly the same weight as a
  harmless synonym (differences of about 0.01). It cannot tell them apart.
- **The reason is structural, not just the embeddings.** Because token t is weighted by the state
  that comes *before* it, a one-word swap at position k leaves that state identical in the chosen
  and rejected answers. So the swapped word looks "perfectly matched", gets slightly above-average
  weight, and **its weight cannot depend on which word was swapped in.** Only later tokens feel the change.
- This is a property of the released implementation on minimal pairs. Whether it matters for
  OTPO's typical (very different) chosen/rejected answers is untested.

Files: `outputs/summary.json`, `outputs/*_sentences.csv`, `outputs/p4_exact_otpo.json`; dashboard
view `dashboard/pilot2.html`.
