# X1b – At its default ε, does WPR's penalty still "see" word distances?

**Status:** DONE 2026-12-12 (approved: "approved"). Verdict: **DEFAULT ε MUTES WPR's GEOMETRY** (positive control worked).

## Why (from X1)

X1 found that, in our models, every neighbour link in WPR's cost graph has a kernel value
exp(−distance/0.01) of about 10⁻³⁰ or smaller. A token's link to itself has value 1, and WPR's
Sinkhorn adds a 10⁻¹⁶ safety floor. If the links are that weak, WPR's per-token penalty may not depend on word distances at
all. It would then act like a plain probability log-ratio, which is what KL does. That would mean
WPR, at its default setting, loses the "semantic-aware" property its paper is about.

## The idea (cat example)

The model's next word after "The best fix is to" is mostly **"trim"**. Now the policy moves the same
small amount of probability, 10%, away from "trim" to one of two other words that the reference model
considered *equally likely*:

- a **neighbour** of "trim" in WPR's graph (close in embedding space, for example "cut"), or
- a **non-neighbour** (far away, not linked).

A real transport cost should charge **less** for the neighbour move: that's WPR's whole point.
A KL-like penalty charges the **same** for both, because it only looks at probabilities, and the
probabilities are matched.

So we compare WPR's actual penalty for the two moves:

- **geometry discount** = (penalty for the far move − penalty for the neighbour move) ÷ |penalty for the far move|
- 0 means WPR ignores distances (KL-like); clearly positive means the neighbour move is cheaper (OT working).

## Built-in positive control

We repeat the comparison at **larger ε** (0.1 and 1.0), where the links aren't vanishingly small. If the
discount shows up there but not at 0.01, we know the test *can* detect geometry, and that the
default setting is what switches it off. If no ε shows a discount, the test is inconclusive.

## Exactness

- WPR's own code runs on Modal (PyTorch). We copy two functions **verbatim**: `sparse_sinkhorn_sequence_topk`
  (ppo_wpr_trainer.py) and the cost/kernel construction including `symmetrize_and_selfloop` (main_wpr.py).
- Settings follow WPR's README: L2 cost, k₁ = 512, k₂ = `top_k` = 128, `max_iter` = 10, `normalize` off.
- The penalty is WPR's dual potential at the sampled token (`f_labels`), which is what enters the
  reward.
- Model: the bf16 Qwen3.5-0.8B (input embeddings for the cost, and real next-token distributions as the reference πref).

## Data

- **Contexts:** 200 WordNet usage-example sentences (from pilot 2, seed 20261212), cut just before a
  content word, placed after the chat prompt, so the model predicts a real next word.
- **Source token:** the reference model's most likely next token. The policy πθ = πref with 10% of
  probability moved from the source to a target.
- **Matched pairs:** within the 128 most likely tokens, a neighbour and a non-neighbour of the source
  whose πref probabilities are within ±10% of each other (the closest-probability pair per context).
  Contexts without such a pair are skipped, and the number used is reported.
- The **same** target pairs are used at every ε.

## Measures

- **Primary:** the median geometry discount at ε = 0.01, 0.1 and 1.0, with 95% bootstrap CIs over
  contexts (1,000 resamples, seed 20261212).
- **Secondary:**
  - the correlation, across all 128 candidate targets per context, between WPR's penalty and the KL
    log-ratio log(πθ/πref) at the target;
  - the same correlation with the source-to-target distance;
  - for each ε, the share of Sinkhorn runs that reached the tolerance within 10 iterations. *(Dropped when
    implementing: measuring it needs changes inside WPR's verbatim function, which would break exactness.)*

## Decision rule (frozen on approval)

- **DEFAULT ε MUTES WPR's GEOMETRY:**
  - at ε = 0.01, the median discount is between −0.1 and +0.1, and its CI lies inside [−0.2, +0.2];
  - **and** at ε = 0.1 or 1.0, the median discount is > +0.2 with a CI above 0 (positive control works).
- **GEOMETRY ACTIVE AT DEFAULT:** at ε = 0.01, the median discount is > +0.2 with a CI above 0.
- **INCONCLUSIVE:** anything else, including the case where no ε shows a discount.

## Known limitations

- One model (Qwen3.5-0.8B), not the SFT models WPR trained. Their embedding scale may differ, which is exactly what controls this effect.
  So the claim will be "with this embedding scale", not "WPR is always KL-like".
- Synthetic policy moves (10% shifted) on real reference distributions, rather than a real PPO run.
- Only a single training-free step; this doesn't measure the downstream training outcome.

## Cost and time

One Modal L4 job, a few minutes, cents. Dashboard: a panel added to `x1.html`.

---

## Results

200 contexts. 40 were skipped because the top word had less than 10% probability, leaving 155 matched (neighbour, far) pairs.
Qwen3.5-0.8B bf16, WPR's code verbatim (k₁ 512, top-k 128, 10 iterations).

| ε | median geometry discount [95% CI] | corr. of penalty with KL log-ratio | corr. with distance |
|---|---|---|---|
| **0.01 (WPR default)** | **0.000** [0.000, 0.000] | **0.95** | 0.17 |
| 0.1 | 0.836 [0.803, 0.857] | 0.54 | 0.40 |
| 1.0 | 1.260 [1.213, 1.321] | 0.48 | 0.39 |

Decision rule:
- At ε = 0.01 the discount is 0 with a CI inside ±0.2.
- At ε = 0.1 and 1.0 it is large and clearly positive, so the positive control works.
- → **DEFAULT ε MUTES WPR's GEOMETRY.**

**Why exactly 0:** in 94% of pairs the two words had *identical* reference probabilities (bf16
rounding creates exact ties, and we picked the closest pair). With equal probabilities, WPR at
ε = 0.01 gives exactly equal penalties. When the probabilities differ slightly, the penalties differ
slightly, following the probabilities, not the distance.

Example: "won by a ___" → neighbour " one" vs far " hair", both p = 0.0025.

| ε | penalty, neighbour | penalty, far |
|---|---|---|
| 0.01 | 0.310 | 0.310 |
| 0.1 | 0.211 | 1.160 |

A discount above 1 (at ε = 1.0) means the neighbour move gets a *negative* penalty, a bonus.

### What it means (plain words)

- **At its default setting, WPR's penalty behaves like a probability log-ratio** (correlation 0.95 with
  KL's per-token term). It charges the same for moving probability to a close word as to a far one.
  The "semantic-aware" transport doesn't happen: with distances of about 0.7 and ε = 0.01, the moves
  along links are numerically negligible.
- **The test can see geometry when it's there:** at ε = 0.1 the neighbour move is about 84% cheaper.
- **Together with X1:** even where WPR's geometry *is* active (larger ε), it would be cheap to move
  toward antonyms about as often as toward synonyms (X1). At the default ε, the geometry is off
  altogether. Neither regime gives a meaning-aware leash.
- **Scope:** this is one model at this embedding scale. WPR's trained models (and any embedding
  rescaling we didn't see) could differ. The claim is conditional: "for models whose embedding
  distances are around 0.7–1.0, ε = 0.01 makes WPR KL-like". A natural follow-up is to ask WPR's
  authors which scale they observed.

