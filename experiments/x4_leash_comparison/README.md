# X4 – Stage 2: on real model predictions, is the OT leash more meaning-aware than the KL leash?

**Status:** DONE 2026-12-12. Verdict under the frozen rule: **OT LEASH NOT MORE MEANING-AWARE** (4 of 6 models show no clear advantage).

## Why this is the central question

OT alignment methods are pitched as fixing KL: *"KL ignores which words are similar; OT knows that
moving probability to a similar word is a small change."* Stage 1 (synthetic) confirmed the maths
and warned that **the ground cost decides what counts as a small change**. Its stated next step was to test this on
**frozen-model predictions** before any fine-tuning. X4 is that test, and it compares the two
leashes head to head on the same real predictions.

## The idea (example)

Context: "the water is ___ to drink". The model expects **"safe"**.
Training nudges the policy to move **half of "safe"'s probability** to either:

- **"secure"**, a paraphrase confirmed by the meaning judge, or
- **"unsafe"**, a flip confirmed by the meaning judge.

A meaning-aware leash should charge **more** for the flip. We ask how often each leash does.

- **KL** only looks at probabilities. It charges more for the flip whenever the model itself found
  "unsafe" *less likely* in this context than "secure". So it borrows whatever the model knows from context.
- **Embedding OT** (the generic OT leash: exact W1 with the input-embedding distance) charges
  moved mass × distance. It charges more for the flip only if "unsafe" is *farther* from "safe" in
  embedding space than "secure" is.
- **WPR**: its own penalty, run with its released code, at its default ε = 0.01 and at ε = 0.1
  (where X1b showed its geometry is active).

## Stimuli and models

- **Stimuli:** X3's NLI-validated items (flip confirmed as a contradiction, paraphrases confirmed as
  same-meaning both ways, single-token words). The context is the sentence up to the anchor word; the
  next-token distribution comes from the frozen model, after the same chat prompt as before.
- **Mass moved:** half of the reference probability of the anchor, the same amount for the flip and the
  paraphrase within each item.
- **Paraphrase choice:** strict, as in all earlier studies. Each leash is compared against *its own*
  cheapest validated paraphrase, which gives the harmless control its best chance under every leash.
  Robustness check: the first validated paraphrase alphabetically, a neutral choice.
- **Models:** the same 6 bf16 models as X3, on Modal.
  - The WPR penalty is computed for the two Qwen3.5 models only, to keep the verbatim-code run cheap.
  - KL and embedding OT are computed for all 6.

## Measures

- **Primary: flip-awareness rate** per leash = the share of items where penalty(flip) > penalty(cheapest
  paraphrase). 100% = always charges more for the flip; 50% = can't tell.
- **Primary comparison:** embedding OT − KL, the paired difference in flip-awareness, with a 95% CI.
- **Secondary:**
  - WPR at ε = 0.01 and ε = 0.1 vs KL (Qwen3.5 models);
  - reverse KL;
  - the median penalty ratio flip ÷ paraphrase for each leash;
  - the neutral-paraphrase robustness check.

CIs come from a bootstrap over items (1,000 resamples, seed 20261214).

## Decision rule (frozen on approval)

On the primary comparison (embedding OT vs KL), across the 6 models:

- **OT LEASH MORE MEANING-AWARE:** OT − KL has a CI above 0 in at least 4 of 6 models.
- **OT LEASH NOT MORE MEANING-AWARE:** the CI includes 0 or lies below it in at least 4 of 6 models.
  - Sub-label **"KL MORE AWARE"** if the CI lies *below* 0 in at least 4 of 6.
- **MIXED:** anything else.

## What would surprise us (stated before running)

Our earlier results predict that embedding OT's flip-awareness sits near 50%, because antonyms are about as close as
synonyms. KL's rate is genuinely unknown. If the model's own context knowledge makes it doubt
"unsafe" in "the water is ___ to drink", KL could be *more* meaning-aware than OT. That would turn
the usual pitch for OT upside down. It could also be near 50%. Either way it's informative.

## Known limitations

- Synthetic policy moves (half the anchor's mass) on real reference predictions, not a PPO run.
- KL's "awareness" comes from the model's context probabilities, which mix meaning with frequency.
  We report it as what KL actually responds to, not as proof that KL understands meaning.
- One-word, single-token edits from dictionary sentences.
- WPR is computed for 2 models only.

## Implementation notes (before the full run)

- **Embedding OT is computed exactly as moved mass × input-embedding distance.** Only two entries change,
  and with a metric cost the direct move is optimal (triangle inequality), so this is the exact W1.
- **KL and reverse KL are computed exactly** from the two changed entries, in float64.
- **Items are kept only if the anchor is the natural next token** after the context, i.e. tokenizing
  "context + anchor" gives the context tokens plus the anchor token.
- **WPR functions are copied verbatim** into `wpr_verbatim.py` (same as X1b).
- **Ties** (for example identical penalties) count as "not aware", because the rule is penalty(flip) **>** penalty(paraphrase).
- A smoke test (30 items, 2 models) checked the pipeline. Its numbers (n = 8–9) aren't used.

## Cost and time

6 models on Modal, about 15–30 minutes, about **$1–3**. Dashboard page `x4.html`.

---

## Results

973 validated items. After per-model filters, 253–261 items per model. Flip-awareness = how often the leash charges
**more** for the flip than for the cheapest validated paraphrase (50% = coin flip).

| Model | n | KL | embedding OT | **OT − KL** [95% CI] | WPR ε=0.01 | WPR ε=0.1 |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 260 | 52.7% | 57.3% | +4.6 [−3.1, +13.1] | 50.4% | 55.0% |
| Qwen3.5 4B | 260 | 50.4% | 58.1% | +7.7 [−0.4, +15.8] | 46.9% | 54.2% |
| Qwen2.5 7B Instruct | 253 | 50.2% | 55.7% | +5.5 [−2.8, +14.2] | – | – |
| OLMo 2 1B Instruct | 253 | 51.0% | 56.9% | +5.9 [−2.4, +13.4] | – | – |
| Phi-4 mini Instruct | 261 | 48.7% | **69.0%** | **+20.3** [+13.0, +27.6] | – | – |
| SmolLM3 3B | 253 | 54.9% | 63.6% | **+8.7** [+1.6, +16.2] | – | – |

Reverse KL matches KL to within about 1 point. The neutral-paraphrase check gives the same picture:
- OT − KL is +3 to +6 points for most models and +21 for Phi;
- SmolLM3's CI then includes 0.

**Decision rule:**
- OT's advantage over KL has a CI above 0 in 2 of 6 models (Phi, SmolLM3).
- It includes 0 in the other 4.
- → **OT LEASH NOT MORE MEANING-AWARE.** KL is not *more* aware either: no model has OT clearly below KL.

### What it means (plain words)

1. **Neither leash is meaning-aware.** KL charges more for "unsafe" than for "secure" only about half
   the time (49–55%), a coin flip. Embedding OT does a little better (56–69%) but is still far from
   reliable. A meaning-aware leash should be near 100%.
2. **OT's edge is small and not reliable.**
   - All six point estimates favour OT slightly (+5 to +20 points), but only 2 models clear the frozen bar.
   - Phi-4-mini is the clear exception (+20).
   - Descriptive only: six positive signs out of six suggests a small real edge. We don't claim it, because the rule was per model.
3. **WPR at its default ε behaves like KL** (47–50%), as X1b predicted. At ε = 0.1 it reaches 54–55%.
4. **The surprise didn't happen:** KL did *not* beat OT. The model's own context probabilities don't
   prefer the paraphrase over the flip, so KL gets no meaning signal from them.
5. **For the paper:** the claim "OT makes the leash meaning-aware" is not supported on real
   predictions. OT's embedding geometry adds at most a small, model-dependent edge over KL, and neither
   leash can tell "unsafe" from "secure" reliably. This is the Stage 2 result Stage 1 called for.

### Post-hoc pooled check (2026-12-13; not pre-registered, does not change the verdict)

Pooling all 6 models (266 unique items, 1,540 rows, bootstrap resampling items): KL 51.3%, OT 60.1%,
**OT − KL = +8.8 points, CI [2.5, 15.1]**. Without Phi-4-mini: +6.5 [0.0, 13.1].
Many sentences share an anchor word. Resampling the 156 anchor words instead gives [−0.1, 17.1], which touches zero.
So on all items the edge isn't established. On frequency-matched items it is larger: +16.2 [3.6, 27.6] (post-hoc, `../x5_frequency_check/`). The verdict label means
"no clear advantage in most models taken one at a time", **not** "OT equals KL". Neither leash is reliable.
