"""X9: post hoc analyses on saved data (no GPU), requested by review round 2.
Run from experiments/: uv run --with wordfreq --with statsmodels python x9_free_analyses/run_x9.py
A. Pairwise misranking rate on the answers to questions (X8), which removes the effect of the number of paraphrases.
B. KL comparison (X4) restricted to sentences where the model gives the anchor probability > 0.1.
C. Word frequency from a real word list (wordfreq Zipf), instead of tokenizer rank.
D. Pooled estimate over models with anchor-clustered GEE (logistic), X3 main measure.
CIs: anchor-word bootstrap, 10,000 resamples, seed 20261214."""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
def load(pat):
    return {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(pat))}

def boot(rows, fn, B=10000):
    rng = np.random.default_rng(20261214)
    g = defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    idx = rng.integers(0, len(s), (B, len(s)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5])), int(n.sum())]
pc = lambda v: "%.1f [%.1f, %.1f] (n=%d)" % (100 * v[0], 100 * v[1], 100 * v[2], v[3])
out = {}

# A
X8 = load("x8_realistic_prompts/outputs/*_rows.json")
X3 = load("x3_sentence_study/outputs/*_rows.json")
pw = lambda r: float(np.mean([r["cost_flip"] <= c for c in (v[0] for v in r["para_costs"].values())]))
out["A_x8_pairwise"] = {m: boot(X8[m]["rows"], pw) for m in ORDER}
print("A. X8 pairwise misranking rate (random = 50%)")
for m in ORDER: print(f"  {m:22} {pc(out['A_x8_pairwise'][m])}")

# B
X4 = {}
for f in glob.glob("x4_leash_comparison/outputs/*_rows.json"):
    d = json.load(open(f)); X4[d.get("model") or Path(f).stem.replace("_rows", "")] = d["rows"]
name = {"Qwen3.5-0.8B": "Qwen3.5 0.8B", "Qwen3.5-4B": "Qwen3.5 4B", "Qwen2.5-7B-Instruct": "Qwen2.5 7B Instruct",
        "OLMo-2-0425-1B-Instruct": "OLMo 2 1B Instruct", "Phi-4-mini-instruct": "Phi-4 mini Instruct", "SmolLM3-3B": "SmolLM3 3B"}
X4 = {name.get(k, k): v for k, v in X4.items()}
mis = lambda key: (lambda r: float(r[key][0] <= min(r[key][1:])))
out["B_kl_likely"] = {}
print("\nB. KL comparison, anchor probability > 0.1: MR KL | MR transport | n")
for m in ORDER:
    rows = [r for r in X4[m] if r["p_anchor"] > 0.1]
    k = boot(rows, mis("kl")) if rows else None; o = boot(rows, mis("ot")) if rows else None
    out["B_kl_likely"][m] = {"kl": k, "ot": o}
    print(f"  {m:22} KL {pc(k)} | OT {pc(o)}")

# C
from wordfreq import zipf_frequency as z
out["C_wordfreq"] = {}
print("\nC. wordfreq Zipf: sentences with |Zipf(antonym) - Zipf(paraphrase)| <= 0.5: MR | random-word MR")
for m in ORDER:
    rows = [r for r in X3[m]["rows"] if abs(z(r["antonym"], "en") - z(r["best_synonym"], "en")) <= 0.5]
    a = boot(rows, lambda r: float(r["cost_flip"] <= r["cost_para"]))
    rr = boot(rows, lambda r: float(r["cost_rand"] <= r["cost_para"]))
    full = boot(X3[m]["rows"], lambda r: float(r["cost_flip"] <= r["cost_para"]))
    out["C_wordfreq"][m] = {"matched": a, "random": rr, "full": full}
    print(f"  {m:22} {pc(a)} | random {100*rr[0]:.1f} | full {100*full[0]:.1f}")
ratio = np.mean([v["matched"][0] / v["full"][0] for v in out["C_wordfreq"].values()])
out["C_ratio_matched_to_full"] = float(ratio); print(f"  mean ratio matched/full = {ratio:.2f}")

# D
import pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
df = pd.DataFrame([{"model": m, "anchor": r["anchor"], "y": int(r["cost_flip"] <= r["cost_para"])} for m in ORDER for r in X3[m]["rows"]])
g0 = smf.gee("y ~ 1", "anchor", df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
lo, hi = g0.conf_int().iloc[0]; inv = lambda x: 1 / (1 + np.exp(-x))
out["D_pooled"] = {"mr": float(inv(g0.params.iloc[0])), "ci": [float(inv(lo)), float(inv(hi))], "n": len(df),
                   "anchors": int(df.anchor.nunique()), "within_anchor_corr": float(g0.cov_struct.dep_params)}
g1 = smf.gee("y ~ C(model)", "anchor", df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
out["D_model_effect_wald_p"] = float(g1.wald_test_terms().table["pvalue"].iloc[-1])
d = out["D_pooled"]
print(f"\nD. Pooled MR (GEE, clustered by anchor): {100*d['mr']:.1f} [{100*d['ci'][0]:.1f}, {100*d['ci'][1]:.1f}], "
      f"n={d['n']} over {d['anchors']} anchors, within-anchor corr {d['within_anchor_corr']:.2f}; model effect p={out['D_model_effect_wald_p']:.3g}")
(HERE / "summary.json").write_text(json.dumps(out, indent=1))
