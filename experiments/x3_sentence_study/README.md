# X3 – Full sentence-level study: do contextual costs treat a meaning flip like a paraphrase?

**Status:** DONE 2026-12-12. Verdict under the frozen rule: **TRAP ROBUST** (4 of 6 models).

## Why (what the pilot left open)

Pilot 2 (`../pilot_sentence_audit/`) found that, at the last layer, swapping a word for its
opposite costs no more than the best synonym swap in 36–40% of sentences. It also had weaknesses we
promised to fix:

| Pilot 2 weakness | X3 fix |
|---|---|
| WordNet "synonyms" were often poor (adequate→equal, finish→finishing), so the paraphrase baseline was weak | **Every paraphrase and flip is checked by an independent meaning judge** (an NLI model, see below) |
| The rule didn't require beating the random-word control (16–27%) | The rule now **requires a margin over the random control** |
| 3 models, 2 families, quantized | **6 models, 4 families**, original bf16 weights |
| Capped at 300–400 sentences per model | **All** sentences that pass the filters |
| Negation thin (50–73 sentences) | Still a secondary measure; the count is reported honestly |

## The question (cat example)

"The best fix is to **gently** trim the claws."
- Paraphrase: "…to **softly** trim the claws." Same meaning.
- Flip: "…to **roughly** trim the claws." Opposite meaning.

A cost that understands meaning should *almost always* call the flip the bigger change. We measure
how often the model's last-layer OT cost gets this wrong.

## Stimuli

- Source and edits as in pilot 2:
  - WordNet usage examples in the same sense as the antonym;
  - single-token, one-word edits;
  - placed as the reply to "Write one sentence.";
  - plus rule-based "not" negation.
- **Meaning judge (new):** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, an open NLI
  model that judges whether one sentence implies or contradicts another. It runs on Modal.
  - A **paraphrase is kept** only if the judge says original ⇒ paraphrase **and** paraphrase ⇒ original
    (entailment probability ≥ 0.5 both ways).
  - A **flip or negation is kept** only if the judge says original vs edit is a **contradiction**
    (probability ≥ 0.5).
  - The best paraphrase is chosen **among the validated ones only** (the one with the lowest cost), as in the pilot.
- **Random control:** a random single-token word in place of the anchor (as in the pilot). No
  NLI filter, since it's meant to be a meaningless edit.
- Each model uses its own tokenizer for the single-token filter, so counts differ by model.
  Target: at least 150 validated items per model; any shortfall is reported.

## Models (Modal, bf16, original weights)

Qwen3.5-0.8B and Qwen3.5-4B (as in the pilots), plus Qwen2.5-7B-Instruct (the scale PLOT and
OTPO used), OLMo-2-0425-1B-Instruct, Phi-4-mini-instruct and SmolLM3-3B. That's 4 families.
Gemma and Llama are left out because they need a licence click on Hugging Face (gated); the pilot's
Gemma results stay as they are.

## Measures (last layer, response tokens, as in the pilot)

- **M1 – flip trap rate** (primary): the share of sentences where the entropic OT cost to the flip is ≤
  the cost to the best validated paraphrase. Same OT setup as the pilot: balanced Sinkhorn, uniform
  weights, ε = 0.05 × the median token distance; exact OT is reported as a robustness check.
  - In plain words: **0% = the cost always sees the flip as bigger (meaning-aware); about 50% = it can't
    tell flips from paraphrases.**
- **M2 – random-word rate:** the same comparison for the random word.
- **Margin over random:** the paired difference M1 − M2 per model, with a CI. If it is above 0, flips are
  treated as *smaller* changes than random, meaningless edits, which is the strongest form of the trap.
- **M3 – negation trap rate** (secondary): as M1, for validated negations.
- **M4 – word-in-context distance:** the anchor's state vs the antonym's state, compared with the best
  validated synonym (as P3 in the pilot).
- **M5 – OTPO weights** (descriptive): OTPO's exact released recipe (as in the pilot update). Weight on
  the flipped word ÷ weight on the paraphrased word.

All rates get 95% bootstrap CIs (1,000 resamples, seed 20261214).

## Decision rule (frozen on approval)

Primary: M1 at the last layer, entropic OT, on NLI-validated items.

- **TRAP ROBUST:** in **at least 4 of 6 models**, M1 ≥ 25% (lower CI bound ≥ 15%).
- **TRAP ABSENT:** M1 < 10% in at least 4 of 6 models.
- **MIXED:** anything else.
- **Reported alongside, not part of the verdict:**
  - the paired flip-minus-random difference per model;
  - M3, M4, M5;
  - the exact-OT check;
  - per-family breakdown.

Why 25%: a meaning-aware cost should get this wrong rarely (under 10%); the pilot saw 36–40% with
weak paraphrases. If validated paraphrases bring the trap rate below 25% in most models, the pilot
overstated the problem, and we report that.

## Known limitations

- The NLI judge is itself a model and makes mistakes, especially on short dictionary fragments ("an
  active toddler"). Its filtering is mechanical, with no hand edits.
- WordNet antonyms are meaning flips, not necessarily harmful ones.
- One-word edits are minimal pairs, unlike typical preference data.
- The cost measured here is OTPO-style (last-layer states); WPR is covered by X1/X1b and PLOT analytically.

## Implementation notes (before the full run)

- Hidden states are the base model's `last_hidden_state` (after the final norm), as in the pilot.
- The OT setup, the median-distance scale (60 sentences), the random-word draw and OTPO's recipe are all ported from pilot 2 and its exact-OTPO update.
- A smoke test (40 items, 2 models) checked the pipeline. Its numbers (n = 1–2) aren't used.
- File: `modal_x3.py`. Outputs: `outputs/` (validated stimuli, per-model rows, summary).

## Cost and time

6 models on Modal (L4; A10G or L40S for the 7B), about 20–40 minutes in total, roughly **$2–4**.
Live progress on a new dashboard page, `x3.html`.

---

## Results

**Meaning judge (NLI):**
- 4,581 candidate sentences.
- 4,294 flips confirmed as contradictions.
- 1,391 of 1,497 paraphrases confirmed as same-meaning in both directions.
- 1,047 sentences have at least one confirmed paraphrase.
- 914 of 938 "not" versions confirmed.
- After each model's single-token filter: 253–261 sentences per model (target ≥ 150 ✓). "Not" versions: only 37–39 per model (thin).

| Model | n | **flip trap** [95% CI] | random trap | **flip − random** | exact OT | "not" trap (n) | word-in-context trap | OTPO weight flip / synonym |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 260 | **37.3%** [31.5, 43.5] | 14.2% | +23.1 [16.5, 28.8] | 40.0% | 26.3% (38) | 42.7% | 1.052 / 1.046 |
| Qwen3.5 4B | 260 | **34.6%** [28.8, 40.4] | 11.2% | +23.5 [16.5, 29.2] | 33.5% | 28.9% (38) | 38.8% | 1.057 / 1.048 |
| Qwen2.5 7B Instruct | 253 | **23.7%** [18.6, 29.2] | 4.7% | +19.0 [13.8, 24.1] | 19.8% | 5.4% (37) | 37.2% | 1.063 / 1.055 |
| OLMo 2 1B Instruct | 253 | **26.9%** [21.3, 32.4] | 9.9% | +17.0 [11.5, 22.1] | 30.4% | 18.9% (37) | 37.9% | 1.064 / 1.054 |
| Phi-4 mini Instruct | 261 | **33.7%** [28.0, 39.5] | 15.7% | +18.0 [12.6, 23.0] | 36.4% | 28.2% (39) | 44.1% | 1.058 / 1.053 |
| SmolLM3 3B | 253 | **20.6%** [15.4, 25.7] | 7.9% | +12.6 [7.9, 17.8] | 19.4% | 21.6% (37) | 33.2% | 1.060 / 1.051 |

**Decision rule:**
- Four models meet "≥ 25% with lower CI ≥ 15%": Qwen3.5 0.8B, Qwen3.5 4B, OLMo, Phi.
- Qwen2.5-7B (23.7%) and SmolLM3 (20.6%) fall just short.
- No model is below 10%.
- → **TRAP ROBUST.**

### What it means (plain words)

1. **The trap survives proper paraphrases.**
   - Even with paraphrases a meaning judge confirmed, the last-layer OT cost calls the meaning flip
     ("gently" → "roughly") **no bigger** than a real paraphrase ("gently" → "softly") in **21–37%** of sentences.
   - This holds across 4 model families. A meaning-aware cost would do this rarely.
2. **Flips look *smaller* than random words.** In every model the flip trap rate is well above the random-word rate
   (+13 to +24 points, all CIs above 0). The cost treats "the opposite word" as closer than a meaningless
   substitution, because antonyms are *related* words. That is exactly the relatedness-vs-meaning confusion.
3. **Bigger isn't clearly better.**
   - The 7B model is somewhat lower (23.7%), but Qwen3.5 4B ≈ 0.8B, and the 3B SmolLM3 is lowest.
   - No clean size trend, so we won't claim one.
4. **Size of the costs (corrected 2026-12-13).** An earlier note said the median flip costs only 1–3% more than the paraphrase.
   That came from the entropic cost, whose built-in offset hides differences. With exact OT the median flip costs 9–31% more and a random word 59–76% more.
5. **OTPO's weighting is blind in every family:** the weight on the flipped word ÷ the weight on the
   synonym is 1.00 for all six models.
6. **Negation is too thin to conclude** (37–39 sentences per model). We report it but don't rely on it.

Compared with pilot 2 (36–40%, with weak synonyms), validated paraphrases lower the rate in some models
(SmolLM3, Qwen2.5-7B) but not in the Qwen3.5 models. The pilot overstated the problem a little, but not its existence.

### Post-hoc robustness checks (2026-12-13; `robustness_check.py`, do not change the verdict)

- **Repeated words.** The 253–261 sentences per model contain only 147–152 distinct anchor words. Resampling words instead of
  sentences widens the intervals slightly. Flip − random stays above 0 in all 6 models (lowest bound +7.7 points).
- **Spelling variants.** Some paraphrases are near-identical spellings ("minimize → minimise"). Dropping them
  (string similarity ≥ 0.8) leaves 222–235 items and *raises* the flip trap a little, to 22–39%.
- **Word frequency** (`../x5_frequency_check/`): on items where antonym and paraphrase are about equally common, the rate drops to 15–33%
  and stays above the random word in all 6 models. Verdict there: WEAKENED. Report both ranges together.
