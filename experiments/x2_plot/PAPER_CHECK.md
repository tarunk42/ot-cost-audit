# X2 prep – PLOT method check (no code released, so this is read from the paper)

**Date:** 2026-12-12. **Source:** arXiv 2604.01837v1 (HTML), read in full apart from the two plot figures.
**Code:** none. No GitHub link in the paper, no pseudo-code, and paper lists show "code: null".

## What PLOT actually does

| Part | What the paper says | Equation |
|---|---|---|
| Cost between tokens i and j | **c_ij = \| ‖e_i‖₂ − ‖e_j‖₂ \|**: the difference of embedding *lengths*, not the distance between embeddings | Eq. 6, 9 |
| Embedding table | "the embedding table E of all tokens"; input or output matrix is **not stated** | Eq. 5 |
| Source distribution | "the model output distribution Q_θ"; positions and aggregation are **not stated** | Sec. 3.2, 3.5 |
| Target distribution | token-frequency difference Q⁺/ΣQ⁺ − Q⁻/ΣQ⁻ (chosen vs rejected responses), shifted by its minimum and normalised | Eq. 4, 7, 8 |
| OT solver | closed-form 1-D W1 over CDFs; **no rule given for ordering the tokens** | Eq. 11–14 |
| Loss | L = L_vanilla + α·L_PLOT, with α = 8, added on top of SFT / DPO / PRO / AOT | Eq. 3 |
| Missing details | learning rate, optimizer, DPO β, LoRA vs full fine-tuning, max length, how tokens are counted | – |

## Three observations that matter for our audit

1. **The cost cannot see meaning, by construction.** It depends only on one number per token, its
   embedding length. Any two tokens with the same length cost 0 to swap, whatever they mean.
   "safe" → "unsafe" is cheap or expensive purely by the accident of their lengths. The paper justifies
   the norm only as a way "to simplify the computational complexity and unify the dimensions". It
   offers no argument that embedding lengths carry meaning.
2. **The ordering is unspecified.** A 1-D W1 is only the true OT cost if tokens are sorted by length.
   If an implementation forms CDFs in token-ID order (Eq. 12 read literally), the "geometry" becomes
   the arbitrary token-ID order. We can't tell which was used without code.
3. **PLOT's own ablation suggests the cost isn't doing much** (Table 3; Llama3.2-3B, DPO-based, attack
   success rate where lower is better):

   | | ZS | GCG | SFS |
   |---|---|---|---|
   | DPO | 8.46 | 30.08 | 25.75 |
   | + DEFT frequency term only | 5.65 | 28.42 | 19.25 |
   | PLOT **without embeddings** (0-1 cost) | 4.91 | 27.25 | 17.83 |
   | PLOT (norm cost) | 4.39 | 26.83 | 16.92 |

   Most of the gain over DPO is already there with the **0-1 cost**, which ignores embeddings entirely.
   The embedding-norm cost adds a further 0.4–0.9 points. The paper's ± values come from repeated attacks,
   not repeated training runs, so whether that last step is real is unclear. Most of the benefit seems
   to come from the **target** (which tokens chosen answers use more often), not from the cost geometry.

## What this means for X2

- A faithful *training* replication isn't possible: there's no code, key settings are missing, and their
  evaluation needs HarmBench attack runs with a 13B judge.
- What we *can* test cheaply and exactly, because the cost formula is fully specified:
  - **(a) Static check:** under PLOT's cost, is "unsafe" closer to "safe" than "secure" is? How many tokens
    are nearly free to swap?
  - **(b) Shuffled-cost check at the signal level:** compute PLOT's loss and its gradient on real model
    outputs with the true norms, with **shuffled** norms, and with the 0-1 cost. If the training signal
    barely changes when the norms are shuffled, the "semantic" cost isn't contributing meaning.
