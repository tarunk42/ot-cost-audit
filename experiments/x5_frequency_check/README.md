# X5 – Is the antonym misranking (X3) just an effect of word rarity?

**Status:** DONE 2026-12-13. Verdict: **WEAKENED**. Rule frozen before any frequency number was computed.

## Why
WordNet paraphrases can be rarer words than the antonyms ("real" → *existent* vs *unreal*). If the cost simply
charges more for rare words, X3's misranking would be about frequency, not meaning.

## Method
Local re-analysis of X3's saved rows. No model runs, no downloads.
- **Primary frequency measure:** token ID in the Qwen3.5 tokenizer. BPE adds tokens roughly from frequent to rare, so a
  lower ID means a more common word. It is a proxy, not a corpus count.
- **Second measure:** WordNet's tagged word counts (+1), independent of any model but sparse.
- gap = log2(rarity of paraphrase) − log2(rarity of antonym). Positive = the paraphrase is rarer.
- **Matched subset (primary):** |gap| ≤ 1, i.e. the two words are within a factor of 2.
- Misranking rate and margin over the random word, as in X3. CIs: bootstrap over anchor words, 2,000 resamples, seed 20261214.

## Decision rule (primary measure, matched subset)
Let R = mean over the six models of (matched rate ÷ full rate).
- **HOLDS:** R ≥ 0.8 and the matched margin over random has a CI above 0 in at least 4 of 6 models.
- **EXPLAINED BY RARITY:** R < 0.5, or the matched margin CI includes 0 in at least 4 of 6 models *with at least 80 matched items each*.
- **WEAKENED:** anything else. If fewer than 80 items match in most models, report it as **UNDERPOWERED**.

## Secondary (reported, not in the rule)
- The half where the antonym is the rarer word (gap ≤ 0), which works against the misranking.
- Antonym vs random word when those two are matched on frequency.
- The same matching applied to X4 (OT and KL).

## Results

| Model | Full rate (X3) | **Matched rate** [95% CI] | Matched items (words) | Matched margin over random |
|---|---|---|---|---|
| Qwen3.5 0.8B | 37.3% | **32.6%** [23.4, 42.9] | 95 (57) | +17.9 [6.3, 29.3] |
| Qwen3.5 4B | 34.6% | **27.1%** [18.8, 36.3] | 96 (58) | +15.6 [6.4, 25.0] |
| Qwen2.5 7B | 23.7% | **17.9%** [11.1, 26.3] | 95 (56) | +13.7 [7.1, 21.0] |
| OLMo 2 1B | 26.9% | **21.3%** [12.5, 31.0] | 94 (57) | +12.8 [3.3, 23.4] |
| Phi-4 mini | 33.3% | **27.5%** [18.6, 38.0] | 91 (53) | +17.6 [9.3, 27.0] |
| SmolLM3 3B | 20.6% | **14.7%** [8.2, 22.3] | 95 (57) | +7.4 [1.1, 14.7] |

**Rule:** mean matched ÷ full = 0.791, just under the 0.8 needed for HOLDS. Margin above 0 in 6 of 6. → **WEAKENED.**
WordNet counts give similar matched rates (17–30%), with fewer items and margins that reach 0 in 4 of 6 models.
On the matched subset only 3 of 6 models would reach X3's 25% bar, so X3's "robust" label depends on the full set.

**The feared explanation doesn't fit.** If rare paraphrases caused the effect, misranking would be lowest where paraphrases are
common. It is highest there. Pooled by gap (post-hoc, `posthoc.py`): paraphrase much commoner 39.5% · matched 23.5% ·
paraphrase much rarer 28.7%. The WordNet measure shows the same order. A frequency *mismatch* in either direction goes
with more misranking; we don't know why.

**X4, matched on frequency.** OT 59–76%, KL 50–56%. Post-hoc pooled OT − KL: +16.2 points [3.6, 27.6] matched, +4.9 [−6.0, 15.4]
not matched (WordNet: +22.4 [2.8, 38.9] and +4.3 [−5.8, 13.5]). So OT's edge over KL looks larger under the fairer comparison.

## What the paper should say
- Report both: 21–37% on all items and 15–33% on frequency-matched items. Never the first alone.
- OT probably has some advantage over KL, clearest when frequency is matched, but it still misses about a quarter to two fifths.

## Limits
Token ID is only a proxy for frequency. Matched subsets have 53–58 distinct words, so intervals are wide. The six models share items.
