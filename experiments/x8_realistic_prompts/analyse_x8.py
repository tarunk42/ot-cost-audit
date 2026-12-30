"""X8 analysis with the frozen X3 rule (README.md). Run from experiments/: uv run python x8_realistic_prompts/analyse_x8.py
CIs: bootstrap over anchor words (ratio of sums), 2,000 resamples, seed 20261214, as X5/X7."""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
X8 = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(HERE / "outputs/*_rows.json")))}
X3 = {d["model"]: d["rows"] for d in (json.load(open(f)) for f in glob.glob(str(HERE.parent / "x3_sentence_study/outputs/*_rows.json")))}

def boot(rows, fn):
    rng = np.random.default_rng(20261214)
    g = defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    b = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(2000)]
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5])), int(n.sum()), len(s)]

ant = lambda r: float(r["cost_flip"] <= r["cost_para"])
rnd = lambda r: float(r["cost_rand"] <= r["cost_para"])
emd = lambda r: float(r["emd_flip"] <= r["emd_para"])
out = {"models": {}}
for m in ORDER:
    rows = X8[m]["rows"]
    out["models"][m] = {"n": len(rows), "mr": boot(rows, ant), "mr_exact": boot(rows, emd), "random": boot(rows, rnd),
                        "margin": boot(rows, lambda r: ant(r) - rnd(r)),
                        "chance": float(np.mean([1 / (len(r["para_costs"]) + 1) for r in rows])),
                        "x3_mr": float(np.mean([ant(r) for r in X3[m]])),
                        "by_domain": {d: float(np.mean([ant(r) for r in rows if r["domain"] == d])) for d in sorted({r["domain"] for r in rows})}}
robust = sum(v["mr"][0] >= 0.25 and v["mr"][1] >= 0.15 for v in out["models"].values())
absent = sum(v["mr"][0] < 0.10 for v in out["models"].values())
out["rule"] = {"robust_models": robust, "absent_models": absent,
               "verdict": "ROBUST" if robust >= 4 else "ABSENT" if absent >= 4 else "MIXED"}
pooled = defaultdict(list)
for m in ORDER:
    for r in X8[m]["rows"]: pooled[r["domain"]].append(ant(r))
out["pooled_by_domain"] = {d: [float(np.mean(v)), len(v)] for d, v in pooled.items()}
(HERE / "outputs" / "summary.json").write_text(json.dumps(out, indent=1))
f = lambda v: "%.1f [%.1f, %.1f]" % (100 * v[0], 100 * v[1], 100 * v[2])
for m, v in out["models"].items():
    print(f"{m:22} n={v['n']:3d} MR {f(v['mr'])} exact {f(v['mr_exact'])} random {f(v['random'])} margin {f(v['margin'])} chance {100*v['chance']:.1f} | X3 {100*v['x3_mr']:.1f}")
print("pooled by domain:", {d: round(100 * v[0], 1) for d, v in out["pooled_by_domain"].items()})
print("RULE:", out["rule"])
