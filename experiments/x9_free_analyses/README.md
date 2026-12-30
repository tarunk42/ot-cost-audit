# X9 — Free analyses after review round 2 (post hoc)

**Status:** DONE 2026-12-15. All post hoc: no pre-specified rules. These analyses use saved data only (no GPU).
**Run** from `experiments/`: `uv run --with wordfreq --with statsmodels --with pandas python x9_free_analyses/run_x9.py` → `summary.json`.
**CIs:** bootstrap over anchor words, 10,000 resamples, seed 20261214.

| Model | A. Pairwise MR, answers to questions (random 50%) | C. MR, word-list frequency matched | B. KL / transport MR, p_anchor > 0.1 (n) |
|---|---|---|---|
| Qwen3.5 0.8B | 29.1 [19.6, 39.0] | 28.1 [18.8, 37.6] (n=89) | 66.7 / 50.0 (18) |
| Qwen3.5 4B | 12.1 [7.0, 17.4] | 26.4 [17.8, 35.6] (n=91) | 57.1 / 52.4 (21) |
| Qwen2.5 7B | 5.9 [1.8, 10.5] | 17.4 [10.1, 25.8] (n=86) | 41.2 / 52.9 (17) |
| OLMo 2 1B | 19.9 [10.8, 29.4] | 22.1 [12.9, 32.2] (n=86) | 47.1 / 52.9 (17) |
| Phi-4 mini | 25.7 [18.6, 33.0] | 30.3 [19.8, 42.2] (n=89) | 61.9 / 33.3 (21) |
| SmolLM3 3B | 15.3 [8.6, 22.4] | 14.3 [7.3, 22.1] (n=84) | 54.5 / 59.1 (22) |

- **A:** On answers to questions, the gap to dictionary sentences shrinks once the number of paraphrases is removed (pairwise 6–29% vs 22–40%), but it remains.
- **B:** Too few sentences for a comparison. Both penalties sit near 50%.
- **C:** Matching on |ΔZipf| ≤ 0.5 (wordfreq, antonym vs cheapest paraphrase) gives 14–30%, which is 78% of the full rate. The tokenizer proxy gave 79%, so the earlier frequency check is confirmed.
- **D:** Pooled GEE logistic model, clustered by anchor: MR 32.5% [27.6, 37.9]. n = 1,540 over 156 anchors. Within-anchor correlation 0.27. The models differ (Wald p ≈ 3e-9).
