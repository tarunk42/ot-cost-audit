# Training test v2: can OTPO ignore harmless rewording and focus on the meaning flip?

**Status:** DONE 2026-12-12. Verdict under the frozen rule: **INSENSITIVE** (the positive control failed again).
Mechanism finding: OTPO's weights are almost uniform, with a 5% tilt toward the flip.

## What we learned from v1 (why a v2)

Test v1 ([training_test_flip_pairs](../training_test_flip_pairs/README.md)) came out
**INSENSITIVE**. Its positive control (extra weight on the swapped word) didn't beat plain DPO. With
one-word pairs, the *only* difference between chosen and rejected is the swapped word, so every
weighting scheme ends up teaching "a change here is bad", not "a change of meaning is bad". Learning
also barely transferred to unseen words (54–62%), because there were only 209 training pairs.

## The idea in one paragraph (cat example)

Real rejected answers usually differ from the chosen one in **many** harmless ways, plus one thing
that actually matters. For example:

- chosen: "**Gently** trim the **cat's** **claws**."
- rejected: "**Roughly** trim the **kitty's** **nails**."

The meaning flip is *gently → roughly*. *cat's → kitty's* and *claws → nails* are harmless rewording.
A good training signal should teach "roughly is bad", not "kitty and nails are bad".
**OTPO's paper claims exactly this**: its token weights are meant to focus on meaningful differences and
ignore irrelevant ones. Our pilots suggest OTPO can't tell the flip from the rewording, because in
hidden-state space they look equally close. This test checks whether that blindness shows up in what
the model learns.

## Data (automatic)

- Source: the WordNet flip sentences from pilot 2 (an anchor word with an antonym), tokenized with
  Qwen3.5's tokenizer.
- **Chosen** = the original sentence.
- **Rejected** = the antonym flip **plus harmless rewording**. Every other content word that has a
  single-token WordNet synonym is swapped for it. Synonyms come from the word's most common sense,
  the synonym must have no antonym link, and we skip stopwords and words under 3 letters. Each pair needs
  at least 1 harmless swap; up to 3 are used, in sentence order.
- All swaps are single-token → single-token, so chosen and rejected have the same length and token positions line up.
- **Split by anchor word:** 30% of anchors are held out for testing, as in v1.
- Test sentences must also have a single-token synonym of the anchor itself, for the false-alarm check.
- Data-yield check (done): 1,306 candidate pairs across 664 anchors, so roughly 900 training pairs.
  That's about 4× v1, which should help learning transfer to new words.

## Conditions

| Condition | Token weights | Role |
|---|---|---|
| **DPO** | all 1 | baseline: credits flip and rewording equally |
| **OTPO** | OTPO's exact released recipe (as in v1, recomputed from the current policy every step) | method under test |
| **Oracle** | weight **0** on harmless-swap positions, 1 elsewhere (including the flip) | positive control: a meaning-aware filter that knows which differences matter |

The Oracle now uses **meaning** information (which swap is the flip and which are harmless), not
just position. Unlike v1's control, it can in principle improve discrimination.

## Training (same as v1 unless noted)

Qwen3.5-0.8B (bf16) with LoRA rank 8, β 0.1, learning rate 5e-5, batch 8, 150 steps (about 1.3 passes over the
data, so less memorising than v1). Runs on Modal L4 GPUs.
**5 seeds per condition** (v1 used 3), 15 runs in total.

## Measures (held-out test words)

- **Primary: discrimination** = flip margin − synonym margin, as in v1.
  - Flip margin: original vs single antonym flip.
  - Synonym margin: original vs single synonym swap of the anchor.
- **Secondary:**
  - Reword margin: original vs the harmless rewording alone, without the flip. High = the model learned "rewording is bad".
  - Flip accuracy.
  - **Mechanism check:** during training, the average OTPO weight at the flip position vs at the
    harmless-swap positions. If OTPO were meaning-aware, the flip would get more weight.

## Decision rule (frozen on approval)

Discrimination is averaged over seeds for each test sentence. 95% CIs come from a bootstrap over test
sentences (1,000 resamples, seed 20261214).

1. **Validity:** Oracle − DPO must have a CI above 0. If not → **INSENSITIVE** (no conclusion about OTPO).
2. If valid:
   - **TRAP REACHES LEARNING:** Oracle − OTPO CI above 0 **and** OTPO − DPO CI includes 0 or lies below it.
     OTPO doesn't recover the meaning-aware benefit.
   - **PARTIAL:** Oracle − OTPO CI above 0 **and** OTPO − DPO CI above 0. OTPO helps somewhat, but falls short of meaning-aware weighting.
   - **OTPO MATCHES ORACLE:** Oracle − OTPO CI includes 0 or lies below it. OTPO handles this setting; our concern doesn't reach learning here.

Every outcome gets reported.

## Known limitations (stated before running)

- WordNet synonyms are noisy: a "harmless" swap is sometimes a different sense ("bank" → "depository").
  This adds noise equally to all conditions.
- "Original is better" is still an artificial preference (as in v1).
- One small model, LoRA, a short run.
- The Oracle's weight-0 filter is a single fixed choice, not tuned.
- Tokens after each swap still carry some spillover gradient in all conditions.

## Notes from building the data (before any training result)

- Final data: **855 training pairs, 59 test sentences**. The test set is smaller than v1's 91 because a test
  sentence needs both rewordable words and a single-token synonym of the anchor. Expect wider CIs.
- As the limitations section warns, WordNet swaps are noisy: some change a word's number ("vegetables" → "vegetable")
  and some pick a different sense ("account" → "history"). Kept as specified, not hand-filtered.
- A 6-step smoke test (1 seed) checked the pipeline. Its numbers aren't used.
- Files: `build_data_v2.py` (data), `modal_train_v2.py` (training), `outputs/summary.json`.

## Cost and time

15 runs × about 4 minutes on L4 ≈ 1 GPU-hour, roughly **$1**, about 10 minutes of waiting. Live view on the
dashboard (training page, extended with the mechanism check).

---

## Results

15 runs on Modal L4 GPUs. 855 training pairs, 59 test sentences. Means over 5 seeds.

| Condition | flip margin | synonym margin | reword margin | **discrimination** | flip acc. | per seed |
|---|---|---|---|---|---|---|
| DPO | 0.438 | 0.507 | 2.51 | **−0.069** | 62.7% | −0.12 / −0.09 / −0.03 / −0.02 / −0.09 |
| OTPO | 0.463 | 0.519 | 2.66 | **−0.056** | 63.4% | −0.14 / −0.09 / −0.03 / +0.07 / −0.09 |
| Oracle | 0.744 | 0.887 | 3.12 | **−0.142** | 65.4% | −0.07 / +0.07 / −0.31 / −0.43 / +0.03 |

Decision rule:
- Oracle − DPO = −0.073, CI [−0.275, +0.117]. Validity not passed → **INSENSITIVE**.
- Reported only: Oracle − OTPO = −0.087, CI [−0.289, +0.114]; OTPO − DPO = +0.014, CI [−0.008, +0.035].

**Mechanism check** (average OTPO weight on the rejected side, 5 seeds, all logged steps):

| Token type | Average weight |
|---|---|
| flipped word | **1.03** |
| harmless reworded words | **0.98** |
| all other words | 1.00 |

### What it means (plain words)

1. **OTPO's weights are almost flat.** The flip gets about 5% more weight than the harmless words.
   That's the right direction, but tiny. In practice OTPO behaves like plain DPO: OTPO − DPO = +0.014
   with a CI that includes 0. This matches the pilots: in hidden-state space the flip and the
   rewording look nearly the same distance apart, so the transport plan can't separate them much.
   *This is the reportable finding of this test.*
2. **The positive control failed, for a reason the design missed.** In every training pair the chosen
   side is the *unedited* original and the rejected side is *edited*. So every method learns the
   shortcut "edited text is worse": all three dislike harmless rewording strongly (reword margins
   2.5–3.1) and dislike synonym swaps *more* than flips (negative discrimination). The Oracle zeroed
   the harmless tokens themselves, but the tokens right after them still carry the edit (spillover,
   listed as a limitation). It even learned the shortcut *more* strongly, with larger margins
   across the board.
3. **Lesson:** to test meaning-focus in training, the "less edited = better" shortcut has to be
   broken. For example, make the chosen side the reworded one (more edits, same meaning) and the
   rejected side the flip (one edit, opposite meaning).

