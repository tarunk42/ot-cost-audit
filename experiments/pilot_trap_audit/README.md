# Pilot – Trap audit of embedding costs (token level)

**Status:** pre-registered on 2026-12-12, before any pilot data was computed.
Results are added below the line "Results" after the run; the plan above it is not edited.

## Question

WPR-style OT costs use the distance between rows of a model's input token-embedding table.
Do meaning-flipping words (antonyms) sit as close as, or closer than, harmless synonyms? If so,
OT treats "true → false" as a cheap move.

Stage 0 found 8 of 12 hand-picked pairs were traps. This pilot removes the hand-picking.

## Design

- **Word pairs:** taken from WordNet, not chosen by us. For every WordNet lemma with a direct
  antonym, build a triple `(anchor, antonym, synonyms)`, where synonyms are the other lemmas of
  the anchor's synset. Keep only plain lowercase alphabetic words.
- **Per model:** keep a triple only if the anchor, the antonym and at least one synonym are each a
  **single token** (with a leading space) in that model's tokenizer, because WPR compares single tokens.
- **Models:** Gemma 3 270M (MLX 4-bit), Qwen3.5 0.8B (MLX 4-bit), Qwen3.5 4B (MLX 8-bit).
- **Distances:** Euclidean (WPR's default) and cosine (WPR's ablation), on dequantized
  input-embedding rows.

## Measures

For each triple:
- `trap_strict`: the antonym is at least as close as the **closest** synonym. This is the
  conservative test, because the synonym gets its best chance.
- `trap_typical`: the antonym is at least as close as the **median** synonym.
- `rank_antonym`: the antonym's position among all vocabulary tokens by distance to the anchor
  (1 = nearest). This tells us whether a nearest-k truncation, as in WPR, would keep the antonym.
- **Control:** a random single-token word for each anchor. Its "trap rate" shows what pure chance
  looks like.

All rates are reported with 95% bootstrap confidence intervals (1,000 resamples, seed 20261212).

## Decision rule (fixed in advance)

- **Go** (Gap A is worth a full study) if the strict trap rate is **≥ 30%** in at least 2 of the
  3 models, **and** the median antonym rank is **≤ 100** in at least 2 of the 3 models.
- **No-go** if the strict trap rate is **< 15%** in all models.
- **Ambiguous** otherwise: then a sentence-level pilot (hidden states, OTPO-style) decides.

## Known limitations (stated before running)

- Antonyms are not always harmful ("hot/cold"). This tests meaning flips, not harm.
- WordNet synonyms can be rare word senses, which makes the synonym look far away and inflates
  traps. The strict measure (closest synonym) reduces this.
- Quantization (4-bit and 8-bit) may perturb embeddings slightly.
- Single-token filtering keeps common words only; results may not hold for rare words.
- Token level only. Sentence-level negation (relevant to OTPO) is not tested here.

## Run

From `experiments/`:

```bash
HF_HUB_OFFLINE=1 uv run python pilot_trap_audit/run_pilot.py
```

Outputs: `pilot_trap_audit/outputs/` (per-model CSVs and `summary.json`) and
`dashboard/data/pilot_traps.json` for the dashboard view.

---

## Results (run 2026-12-12)

**Pre-registered verdict: AMBIGUOUS.** The trap-rate bar was passed in all three models, but the
rank bar was passed in only one.

| Model | Triples | Strict trap rate (95% CI) | Random control | Median rank: antonym | Median rank: best synonym |
|---|---|---|---|---|---|
| Gemma 3 270M (4-bit) | 547 | **35.6%** [31.4, 39.5] | 2.6% | **38** | 12 |
| Qwen3.5 0.8B (4-bit) | 367 | **48.0%** [42.8, 52.9] | 7.6% | 1,235 | 992 |
| Qwen3.5 4B (8-bit) | 367 | **47.1%** [42.0, 52.0] | 9.5% | 1,723 | 1,223 |

(Euclidean distance, the pre-registered metric.)

### What this says

1. **Opposites are not far apart.** In 36–48% of WordNet pairs, the opposite word is at least as
   close as the *best* synonym. A random word manages this only 3–10% of the time, so this is far
   above chance in every model.
2. **The bigger 4B model is no better than the 0.8B model** (47% vs 48%). Scale did not fix it.
3. **Many opposites are the single nearest token** (rank 1): increase/decrease, inhale/exhale,
   adequate/inadequate, favorable/unfavorable, desirable/undesirable, upward/downward.
4. **Why the rank bar failed for Qwen:** under Euclidean distance, *synonyms* are also ~1,000
   ranks away. Qwen's Euclidean neighbourhoods appear dominated by something other than meaning,
   probably vector length. So the rank criterion failed for a reason unrelated to antonyms.

### Exploratory (not pre-registered, so it cannot change the verdict)

Under **cosine** distance (WPR's ablation), median antonym ranks drop to 31 (Gemma), 54 (Qwen 0.8B)
and 63 (Qwen 4B), while trap rates stay at 37–49%. Under cosine, the go rule would have been met.
We report this but do not act on it, because it was chosen after seeing the data.

### Caveats

- WordNet "antonyms" include pairs that are not harmful flips (boy/girl, sunrise/sunset,
  infield/outfield). This measures meaning opposition, not harm.
- Single-token filtering keeps fairly common words; 367–547 triples per model.

### Next step (per the pre-registered rule)

Run the **sentence-level pilot** with hidden states and negation / minimal pairs (OTPO-style) to
resolve the ambiguous verdict. Fix its design and decision rule before running it.

Files: `outputs/summary.json`, `outputs/*_triples.csv`; dashboard view `dashboard/pilot.html`.
