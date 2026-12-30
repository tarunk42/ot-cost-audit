# X1 – WPR neighbourhood check: is "unsafe" one of "safe"'s allowed moves?

**Status:** DONE 2026-12-12 (approved: "approved, go ahead and run it"). Verdict: **WPR TRAP CONFIRMED** (2 of 3 models).
Plus an unplanned but important observation about WPR's default ε (see Results).

## WPR in one paragraph (from its released code, not just the paper)

WPR (Na et al., ICLR 2026; code github.com/aailab-kaist/wpr @ da78884) replaces the KL leash in
RLHF with an optimal-transport leash over the next-token distribution. Its cost is a **graph**:

- every token is linked to its **k₁ = 512 nearest tokens**, by Euclidean distance in the
  reference model's **input embedding table** (`ref_model.model.embed_tokens`);
- links are made two-way, and every token links to itself;
- probability can only be moved **along these links**, at a price equal to the distance. Moving
  probability to a token outside a word's neighbourhood is not allowed;
- training then keeps only the top k₂ = 128 most likely tokens and runs Sinkhorn with ε = 0.01
  (the default; the README's example command doesn't override it).

Settings (`main_wpr.py` and the README): `cost_type=L2`, `cost_dim=512`, `top_k=128`, `epsilon=0.01`, `max_iter=10`.

## The question (cat example)

Suppose the model shifts probability in "The best fix is to **trim** / **cut** / **hit**…". WPR's paper
says its cost is *semantic-aware*: cheap moves should be between words that mean similar things.
So for a word like "safe":

- Is **"secure"** (synonym) one of its 512 allowed neighbours? It should be.
- Is **"unsafe"** (antonym) one of them? Ideally not, or at least not as cheaply.

If antonyms are allowed moves about as often as synonyms, WPR's leash treats "flip the meaning" as
a small, local change. That's the semantic trap, inside WPR's actual cost.

## What we already know (stated up front)

This is largely a **re-analysis** of the token pilot's word triples, using WPR's exact recipe.
The token pilot found median antonym ranks of 38 (Gemma 3 270M), 1,235 (Qwen3.5 0.8B) and
1,723 (Qwen3.5 4B) among all tokens. So we can already predict that **most** Gemma antonyms are
inside the 512-neighbourhood, and **a sizeable minority** of Qwen ones. The new things X1 adds:

1. WPR's exact neighbourhood rule (k₁ = 512, two-way links) instead of rank thresholds of 10/50/100;
2. the comparison that matters for "semantic-aware": **antonym vs synonym** admission rates;
3. a check of whether WPR's default ε = 0.01 actually lets probability move along these links;
4. a check that 4-bit quantization didn't distort the embedding distances (full-precision bf16 table).

## Data and models

- The token pilot's WordNet (anchor, synonyms, antonym) triples, filtered to single tokens per model
  (the design said 547 / 734 / 734 triples; the actual counts are 547 / 367 / 367. The Qwen figure in the draft was a guess I didn't check, corrected here).
- Same 3 models as the token pilot (Gemma 3 270M 4-bit, Qwen3.5 0.8B 4-bit, Qwen3.5 4B 8-bit), using
  dequantized input embeddings, run locally on the Mac.
- **Quantization check:** the bf16 Qwen3.5-0.8B embedding table (already cached on Modal).
- Random control: for each anchor, a random single-token word from the same WordNet word pool
  (seed 20261212), as in the token pilot.

## Measures (per model)

- **M1 – admission rates** (primary). The share of anchors whose neighbourhood under WPR's
  rule contains:
  - the antonym;
  - the best synonym (the closest one);
  - the random word.
- **M2 – cost when admitted.** Among anchors whose neighbourhood contains *both* the antonym and the
  best synonym: the share where moving to the antonym is **cheaper** than moving to the best synonym.
- **M3 – is the leash active? (descriptive).** For admitted antonym and synonym links, the share
  whose Sinkhorn kernel value exp(−distance/0.01) is numerically non-zero in float32. If almost all are
  zero, WPR at its default ε barely lets probability move along *any* link. The trap would then live in
  the cost graph, but the default setting would mute it. This changes how we write it up.
- **Quantization check:** the M1 rates from the bf16 table vs the 4-bit table for Qwen3.5-0.8B.

95% CIs from a bootstrap over anchors (1,000 resamples, seed 20261212).

## Decision rule (frozen on approval)

- **WPR TRAP CONFIRMED:** in at least 2 of 3 models, all three hold:
  - the antonym admission rate is ≥ 25%;
  - it is ≥ 20× the random-word rate;
  - it is ≥ half the best-synonym rate (antonyms are nearly as "allowed" as synonyms).
- **NO TRAP:** the antonym admission rate is < 5% in at least 2 of 3 models.
- **MIXED:** anything else.
- **Separate flag, reported alongside the verdict:** if M3 shows usable kernel values for < 10% of
  admitted links in at least 2 models, we report "default ε mutes the neighbourhood". The verdict
  then describes WPR's *cost*, not its default *training signal*.

## Known limitations

- These are instruct models with small, quantized weights, not the SFT checkpoints WPR trained.
  The bf16 check covers quantization only.
- Single-token WordNet words only; multi-token words are out of scope.
- WPR also limits each step to the 128 most likely tokens. Whether an antonym appears there depends
  on the prompt; X1 measures the cost graph, not live training.

## Cost and time

Local Mac run of a few minutes, plus a small Modal job for the bf16 check (cents). Dashboard: a new
`x1.html` page with admission-rate bars per model and the kernel-activity check.

---

## Results

| Model | triples | antonym admitted | closest synonym admitted | random admitted | antonym cheaper (when both admitted) |
|---|---|---|---|---|---|
| Gemma 3 270M (4-bit) | 547 | **83.7%** [80.4, 86.8] | 83.5% [80.6, 86.5] | 4.4% [2.7, 6.2] | 32.2% [27.6, 36.7] (n=398) |
| Qwen3.5 0.8B (4-bit) | 367 | **48.2%** [42.8, 53.1] | 51.5% [46.3, 56.7] | 0.0% | 53.2% [44.0, 62.4] (n=109) |
| Qwen3.5 4B (8-bit) | 367 | **45.2%** [40.1, 50.1] | 48.8% [43.6, 54.0] | 0.0% | 50.5% [41.2, 60.8] (n=97) |
| Qwen3.5 0.8B (**bf16**, quantization check) | 367 | 48.5% [42.8, 53.4] | 52.6% [47.4, 57.8] | 0.0% | 54.5% [45.5, 63.6] (n=110) |

**Decision rule:**
- Qwen 0.8B and Qwen 4B meet all three criteria.
- Gemma fails only the "20× random" test: random words get in 4.4% of the time, because Gemma's 512-neighbourhoods are
  relatively wide for its embedding scale.
- 2 of 3 models qualify → **WPR TRAP CONFIRMED**.
- The quantization check agrees with the 4-bit model to within one percentage point.

**Kernel check (M3) at ε = 0.01:**
- Median link distances are 0.7–1.0, so the kernel exp(−d/0.01) is around 10⁻³⁰ to 10⁻⁴⁴.
- These values are non-zero in float32, so the frozen "muted" flag (non-zero for < 10% of links) is
  **not triggered**.
- But **no admitted antonym link, and essentially no synonym link (0–1%), reaches 10⁻¹⁶**, the
  safety floor WPR's own Sinkhorn code adds. A token's link to itself has kernel value 1. So in these
  models, at the default ε, the neighbour links are roughly 30 orders of magnitude weaker than "stay
  put".
- **My frozen flag used the wrong bar** ("non-zero" instead of "comparable to the floor or to the
  self-link"). I report the frozen flag as specified and state the substantive point separately.

### What it means (plain words)

1. **WPR's cost graph does not separate opposites from synonyms.** In both Qwen models, "unsafe"
   is an allowed neighbour of "safe" about as often as a real synonym is (45–48% vs 49–53%). When both
   are allowed, the antonym is the *cheaper* move about half the time, a coin flip. In Gemma, almost
   everything nearby gets in, antonyms and synonyms alike (about 84%). The "semantic-aware" neighbourhood
   is a closeness neighbourhood: it doesn't know about meaning flips.
2. **Unplanned but important: at its default ε, WPR may barely use the graph at all** (in our models). With
   raw embedding distances of about 0.7–1.0 and ε = 0.01, the moves along links are numerically
   negligible next to staying put. If the same holds for the models WPR trained, its penalty may
   behave much more like a plain per-token log-ratio (KL-like) than like a transport cost. **This is a
   hypothesis, not a result.** It needs a direct check (simulate WPR's penalty with its own code at
   ε = 0.01 vs a larger ε), and WPR's trained models may have a different embedding scale.
3. **For the paper:** two independent OT alignment methods (WPR's static graph, OTPO's contextual
   weights) inherit the same blind spot from embedding geometry.

