# Training test v3: a spillover-free Oracle (last attempt, hard stop)

**Status:** DONE 2026-12-12. Verdict under the frozen rule: **INSENSITIVE** (narrowly). Hard stop applied: the training question goes to future work.
**Hard stop (agreed before running):** if v3 is also INSENSITIVE, the training question goes to
"future work" in the paper and we stop running training tests.

## What v1 and v2 taught us

| Test | Pairs | Why the control failed |
|---|---|---|
| v1 | one-word flip | every weighting learned "a change *here* is bad"; nothing told meaning apart from position |
| v2 | flip + harmless rewording anywhere | everyone learned "edited text is worse". The Oracle zeroed the harmless words, but **the tokens right after them still carried the edit** (spillover) |

v2 also gave the solid mechanism result: OTPO's weights were nearly flat (flip 1.03, harmless 0.98, other 1.00).

## The fix in one paragraph (cat example)

Put the harmless rewording **after** the flip, and let the Oracle use **only the flipped word**:

- chosen: "Gently trim the cat's claws."
- rejected: "**Roughly** trim the **kitty's** **nails**."

Everything *before* "Roughly" is identical in both answers. So the Oracle compares just one thing:
how likely "Gently" vs "Roughly" is after the same words. That's a pure meaning signal, with zero
information about the rewording. DPO and OTPO also see the harmless edits that come later
(*kitty's*, *nails*) and can pick up the shortcut "rewording is bad". If OTPO really filtered out
irrelevant differences, as its paper says, it would behave like the Oracle. If its weights stay
flat, it behaves like DPO.

## Data (automatic)

- Same source and rules as v2 (WordNet flip sentences, single-token swaps, synonyms from the most
  common sense, no antonym links, stopwords and words under 3 letters skipped), with one change:
  **harmless swaps are taken only from words after the flipped word** (up to 3; at least 1 per training pair).
- Chosen = original. Rejected = flip + those later harmless swaps. Same token length, positions aligned.
- Split by anchor word, 30% held out (seed 20261214), **chosen among all flip items**.
- Test sentences only need a single-token synonym of the anchor; they no longer need rewordable
  words. This should give a larger test set than v2's 59. The secondary reword margin uses the test
  sentences that do have later rewordable words.
- Data-yield check (done): about 600 training pairs.

## Conditions

| Condition | Token weights | Role |
|---|---|---|
| **DPO** | all 1 | baseline |
| **OTPO** | OTPO's exact released recipe (as in v1/v2) | method under test |
| **Oracle** | weight 1 on the flipped word, **0 on every token after it** (tokens before it are identical, so they cancel out) | spillover-free, meaning-aware positive control |

## Training, measures, rule

- **Training:** same as v2. Qwen3.5-0.8B (bf16) with LoRA rank 8, β 0.1, learning rate 5e-5, batch 8, 150 steps, 5 seeds, Modal L4.
- **Primary measure:** discrimination = flip margin − synonym margin on held-out words, as before.
- **Secondary measures:** reword margin, flip accuracy, and the OTPO mechanism check (weight on flip vs harmless vs other).
- **Decision rule:** identical to v2.
  1. **Validity:** Oracle − DPO CI above 0, otherwise **INSENSITIVE** → hard stop.
  2. If valid, three outcomes:
     - **TRAP REACHES LEARNING:** Oracle − OTPO CI above 0, and OTPO − DPO CI includes 0 or lies below it.
     - **PARTIAL:** Oracle − OTPO CI above 0, and OTPO − DPO CI above 0.
     - **OTPO MATCHES ORACLE:** Oracle − OTPO CI includes 0 or lies below it.
- Bootstrap over test sentences (1,000 resamples, seed 20261214), seeds averaged per sentence.

## Known risk (stated before running)

Training only on "Gently ≻ Roughly" may teach "keep the original word" rather than "avoid the
opposite word". It could then also dislike synonyms ("Gently" → "Softly"), as v1's control did,
which would hurt the Oracle's discrimination. If so, the verdict is INSENSITIVE and we stop, as agreed.
Other limitations are the same as v2: noisy WordNet swaps, an artificial preference, one small model.

## Notes from building the data (before any training result)

- Final data: **585 training pairs, 109 test sentences** (v2 had 59).
- WordNet swaps are as noisy as expected (for example "rail" → "railing"). Kept as specified.
- A 6-step smoke test checked the pipeline. Its numbers aren't used.
- Files: `build_data_v3.py`, `modal_train_v3.py`, `outputs/summary.json`.

## Cost and time

15 runs, about $1, roughly 10 minutes. Live view: `training.html?data=training_test_v3`.

---

## Results

15 runs on Modal L4 GPUs. 585 training pairs, 109 test sentences. Means over 5 seeds.

| Condition | flip margin | synonym margin | reword margin | **discrimination** | flip acc. |
|---|---|---|---|---|---|
| DPO | 0.188 | 0.188 | 0.734 | **−0.000** | 59.5% |
| OTPO | 0.195 | 0.195 | 0.739 | **+0.000** | 59.3% |
| Oracle | 0.144 | 0.049 | 0.108 | **+0.095** | 56.2% |

Per-seed discrimination:
- DPO: +0.035 / +0.012 / +0.016 / −0.063 / −0.001
- OTPO: +0.001 / +0.034 / +0.027 / −0.056 / −0.005
- Oracle: +0.035 / +0.061 / +0.126 / +0.142 / +0.111

Per-seed reword margin:
- DPO: 0.72 / 0.75 / 0.74 / 0.70 / 0.77
- OTPO: 0.71 / 0.76 / 0.73 / 0.72 / 0.78
- Oracle: 0.11 / 0.12 / 0.11 / 0.11 / 0.10

**Decision rule:**
- Oracle − DPO = +0.095, CI [−0.020, +0.213]. The interval just includes 0, so validity is **not** passed
  → **INSENSITIVE**. Hard stop applied, as agreed before running.
- Reported only: Oracle − OTPO = +0.095, CI [−0.040, +0.214]. OTPO − DPO = +0.001, CI [−0.016, +0.019].

**Mechanism check** (average OTPO weight, rejected side): flip **1.07**, harmless **0.94**, other 1.00.

### What it means (plain words, without overclaiming)

- **Under our own rule this test is inconclusive**, and we stop as agreed. It is not evidence that OTPO hurts learning.
- **Descriptively, the pattern points the expected way:**
  - All 5 Oracle seeds discriminate (+0.04 to +0.14). DPO and OTPO sit around 0.
  - DPO and OTPO dislike harmless rewording about **7× more** than the Oracle does (0.73 vs 0.11, consistent across every seed). They absorbed the "rewording is bad" shortcut that the Oracle couldn't see.
  - Those are secondary measures with no pre-registered threshold. They're suggestive, not confirmatory.
- **OTPO behaved the same as plain DPO.** OTPO − DPO = +0.001 with a tight interval (±0.02), across
  three different test designs (v1–v3). Its weights tilt only slightly toward the flip (1.07 vs
  0.94): the right direction, but too small to change what is learned here.
- **For the paper:** "OTPO's weighting is nearly uniform on meaning-flip pairs and, in our small
  training tests, gave no measurable benefit over DPO. Whether meaning-blind weighting *harms*
  learning is left to a larger study." The v3 data suggest a larger test set (the main source of
  uncertainty) would likely settle it.

