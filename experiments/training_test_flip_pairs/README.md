# Training test – Does OTPO-style weighting change what a model learns on flip pairs?

**Status:** DONE 2026-12-12. Verdict under the frozen rule: **INSENSITIVE** (the positive control failed).

## Why

The pilots showed OTPO's released weighting gives a flipped word the same weight as a harmless
synonym, and down-weights the words after the edit. This test asks whether that changes **what a
model learns**. That is the result a paper needs.

## The idea in one paragraph

We train a small model on preference pairs that differ by **one meaning-flipping word**
(chosen = original sentence, rejected = the same sentence with the antonym). A good training signal
should teach the model "flipping the meaning is bad", **not** "changing any word is bad". So after
training we test on **unseen** sentences: does the model now dislike flips (good) without also
disliking harmless synonym swaps (false alarm)? We compare three ways of weighting the tokens.

## Conditions

| Condition | Token weights | Role |
|---|---|---|
| **DPO** | all 1 | standard baseline |
| **OTPO** | OTPO's exact released recipe (cost ÷ max, state at t−1, unbalanced Sinkhorn, reg 1.0, reg_m 0.2), recomputed from the current policy every step | the method under test |
| **Oracle** | the swapped word gets weight 3, all others 1 (TD-DPO-style "upweight what differs") | **positive control**: shows the test can detect a weighting effect at all |

## Data (automatic, not hand-picked)

- WordNet usage-example sentences with an antonym flip, built exactly as in pilot 2, for Qwen3.5 0.8B.
- Each pair is placed after a fixed user prompt ("Write one sentence.").
- **Split by anchor word**, so test words never appear in training: 70% train, 30% test.
- Each test sentence also gets a **synonym swap** (best single-token synonym) for the false-alarm check.

## Training

- Model: Qwen3.5 0.8B (MLX 4-bit) with LoRA (rank 8, attention and MLP projections). The frozen
  base model is the reference model.
- DPO loss with β = 0.1, AdamW, learning rate 5e-5, batch 8, **150 steps**.
- **3 seeds per condition**, 9 runs in total. Same data order across conditions within a seed.

## Measures (on held-out test sentences)

The DPO "implicit reward margin" of a pair is
β·[log π(chosen)/π_ref(chosen) − log π(rejected)/π_ref(rejected)], summed over response tokens.

- **Flip margin:** the average margin for (original vs antonym flip). Higher = learned to dislike flips.
- **Synonym margin:** the average margin for (original vs synonym swap). Higher = false alarms.
- **Discrimination = flip margin − synonym margin.** This is the primary measure: it rewards
  disliking flips more than harmless rewordings.
- Also reported: flip accuracy (margin > 0), plus training curves.

## Decision rule (to be frozen on approval)

Primary comparison: **discrimination, OTPO vs DPO**, pooled over 3 seeds. 95% CI from a
bootstrap over test sentences (1,000 resamples, seed 20261214), with seeds averaged per sentence.

1. **Validity check first:** Oracle discrimination must exceed DPO's (CI of the difference above 0).
   If not, the test is **INSENSITIVE** and no conclusion about OTPO is drawn.
2. If valid:
   - **Trap reaches learning:** OTPO discrimination is *lower* than DPO's (CI of OTPO − DPO below 0).
   - **No effect detected:** the CI includes 0. OTPO's blindness doesn't change learning here.
     This is still a reportable finding.
   - **OTPO helps:** the CI is above 0.

## Known limitations (stated before running)

- "Prefer the original over the antonym" is an artificial preference; the original is not "better",
  just un-flipped. This tests whether the training signal focuses on the meaning flip, not real-world harm.
- One small model, LoRA, a short run, 4-bit weights.
- Minimal one-word pairs are the setting where OTPO's weighting is most affected; typical OTPO data
  differs much more between chosen and rejected.
- The Oracle's weight of 3 is a single fixed choice, not tuned.

## Live view

The run writes progress to `dashboard/data/training_test.json` every few steps. The dashboard page
`dashboard/training.html` shows the loss and margins as they change (this is Stage 0 Part B).

## Changes made before the real run (recorded honestly)

- **Backend moved from the Mac to Modal (L4 GPU, PyTorch).** On the M1, Qwen3.5 training took about
  100 s per step (its attention layer has no differentiable fast path in MLX), so the full test would
  have taken days. The script `modal_train.py` is a PyTorch port of `run_training_test.py`.
- Because of this, the model is the **original bf16 Qwen3.5-0.8B** (`Qwen/Qwen3.5-0.8B`), not the 4-bit
  MLX copy. It uses the same tokenizer, so the data are identical (209 train / 91 test pairs, split by anchor word).
- LoRA uses rank 8 with alpha 16, on q/k/v/o/gate/up/down projections (PEFT defaults; the MLX
  "scale 20" setting doesn't carry over to PEFT).
- A 6-step smoke test (1 seed) confirmed the pipeline runs. Its numbers mean nothing at 6 steps and
  are not used.
- None of these changes touch the conditions, measures or decision rule.

## Files

- `modal_train.py`: the script actually used (Modal, PyTorch)
- `run_training_test.py`: the original MLX version, also used to build the data
- `outputs/summary.json`

---

## Results

9 runs on Modal L4 GPUs, about 3 minutes each. All runs reached 100% accuracy on their training pairs.
Held-out test: 91 sentences, means over 3 seeds.

| Condition | flip margin | synonym margin | **discrimination** | flip accuracy | per seed |
|---|---|---|---|---|---|
| DPO | 0.129 | −0.043 | **0.171** | 54.2% | 0.173 / 0.203 / 0.138 |
| OTPO | 0.148 | −0.052 | **0.200** | 56.8% | 0.212 / 0.236 / 0.153 |
| Oracle | 0.185 | +0.109 | **0.075** | 61.5% | 0.066 / 0.093 / 0.067 |

Decision rule:
- Oracle − DPO = −0.096, 95% CI [−0.262, +0.050]. The validity check is **not** passed, so the verdict is **INSENSITIVE**.
- OTPO − DPO = +0.029, 95% CI [−0.012, +0.071]. Reported for completeness only; under the frozen
  rule, no conclusion about OTPO is drawn.

### What it means (plain words)

- **The positive control was the wrong control.** Upweighting the swapped word made the model dislike
  flips the most (highest flip margin), but it *also* made it dislike synonym swaps (synonym margin
  +0.109). A synonym swap edits the same position, so "pay attention to the edited word" teaches
  "any change here is bad", not "a meaning change is bad". Our measure (discrimination) needs a
  signal that knows meaning, and **no position-based weighting can supply that**, Oracle included.
- **Learning barely transfers to unseen words.** Flip accuracy on held-out words is only 54–62%
  (50% = chance). The model mostly memorised its 209 training pairs.
- **No sign that OTPO hurts in this setting.** If anything it is slightly ahead of DPO, but the
  interval includes 0.
- **Lesson for the next design:** the test can only show a weighting effect if it includes a
  condition that is known to help. A semantics-aware oracle (for example, weights from a meaning
  judge, or training pairs that include synonym swaps as "not worse") is needed before the
  question "does OTPO's blindness hurt learning?" can be answered.

