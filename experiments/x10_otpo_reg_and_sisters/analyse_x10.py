"""X10 analysis with the frozen rules in README.md. Run from experiments/: uv run python x10_otpo_reg_and_sisters/analyse_x10.py
CIs: anchor-word bootstrap, 2,000 resamples, seed 20261214 (as X7)."""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
D = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(HERE / "outputs/*.json")) if Path(f).name not in ("sisters.json", "summary.json", "posthoc_sisters.json"))}

def groups(rows, fn):
    g = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None: g[r["anchor"]].append(v)
    return list(g.values())

def boot_rate(rows, fn):
    gs = groups(rows, fn); rng = np.random.default_rng(20261214)
    s = np.array([sum(v) for v in gs]); n = np.array([len(v) for v in gs])
    idx = rng.integers(0, len(s), (2000, len(s)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5])), int(n.sum())]

def boot_median(rows, fn):
    gs = groups(rows, fn); rng = np.random.default_rng(20261214)
    flat = np.concatenate([np.array(v) for v in gs])
    b = [np.median(np.concatenate([np.array(gs[i]) for i in rng.integers(0, len(gs), len(gs))])) for _ in range(2000)]
    return [float(np.median(flat)), *map(float, np.percentile(b, [2.5, 97.5])), int(len(flat))]

out = {"per_model": {}}
f = lambda v: "%.3f [%.3f, %.3f] n=%d" % tuple(v)
p = lambda v: "%.1f [%.1f, %.1f] n=%d" % (100 * v[0], 100 * v[1], 100 * v[2], v[3])
for m in ORDER:
    rows = D[m]["rows"]
    o = {}
    for key in ("released_1.0", "edited_1.0", "released_0.1", "edited_0.1"):
        o[key] = boot_median(rows, lambda r, k=key: r[f"otpo_{k}"][0] / r[f"otpo_{k}"][1] if f"otpo_{k}" in r else None)
    o["edited_0.1_level"] = float(np.median([r["otpo_edited_0.1"][1] for r in rows if "otpo_edited_0.1" in r]))
    sr = [r for r in rows if "sister" in r]
    o["sister"] = {"n": len(sr), "antonym": boot_rate(sr, lambda r: float(r["cost_flip"] <= r["cost_para"])),
                   "sister": boot_rate(sr, lambda r: float(r["cost_sister"] <= r["cost_para"])),
                   "random": boot_rate(sr, lambda r: float(r["cost_rand"] <= r["cost_para"])),
                   "sister_lt_antonym": boot_rate(sr, lambda r: float(r["cost_sister"] < r["cost_flip"]))}
    out["per_model"][m] = o
    print(f"{m:22} OTPO ratio released1.0 {f(o['released_1.0'])} | edited1.0 {f(o['edited_1.0'])} | "
          f"released0.1 {f(o['released_0.1'])} | edited0.1 {f(o['edited_0.1'])} (paraphrase weight {o['edited_0.1_level']:.2f})")
    s = o["sister"]
    print(f"{'':22} sisters n={s['n']}: antonym {p(s['antonym'])} | sister {p(s['sister'])} | random {p(s['random'])} | sister<antonym {p(s['sister_lt_antonym'])}")

pm = out["per_model"]
reg = sum(v["edited_0.1"][0] <= 0.95 and v["edited_0.1"][2] < 1 for v in pm.values())
out["rule_otpo_reg"] = {"models": reg, "verdict": "REGULARIZATION MATTERS" if reg >= 4 else "NEAR-EQUAL WEIGHTS HOLD AT 0.1"}
counted = {m: v["sister"] for m, v in pm.items() if v["sister"]["n"] >= 30}
rel = sum(s["sister"][0] >= s["antonym"][0] - 0.10 and s["sister"][0] >= s["random"][0] + 0.10 for s in counted.values())
spec = sum(s["sister"][0] < s["antonym"][0] - 0.10 for s in counted.values())
out["rule_sister"] = {"counted": len(counted), "relatedness": rel, "antonym_specific": spec,
                      "verdict": "INCONCLUSIVE (TOO FEW ITEMS)" if len(counted) < 4 else
                      "RELATEDNESS" if rel >= 4 else "ANTONYM-SPECIFIC" if spec >= 4 else "MIXED"}
print("\nRULES:", json.dumps({k: out[k] for k in ("rule_otpo_reg", "rule_sister")}))
(HERE / "outputs" / "summary.json").write_text(json.dumps(out, indent=1))
