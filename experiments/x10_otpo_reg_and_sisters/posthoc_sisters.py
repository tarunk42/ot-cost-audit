"""Post hoc (review round 3): is the sister-term result explained by sister terms being rarer?
Paired anchor-bootstrap CI for antonym MR - sister MR, Zipf frequencies, and the rate on frequency-matched items
(|Zipf(sister) - Zipf(antonym)| <= 0.5). Run: uv run --with wordfreq python x10_otpo_reg_and_sisters/posthoc_sisters.py"""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from wordfreq import zipf_frequency as z

HERE = Path(__file__).parent
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
D = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(HERE / "outputs/*.json")) if Path(f).name not in ("sisters.json", "summary.json", "posthoc_sisters.json"))}
def boot(rows, fn):
    g = defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    idx = np.random.default_rng(20261214).integers(0, len(s), (10000, len(s)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5])), int(n.sum())]
ant = lambda r: float(r["cost_flip"] <= r["cost_para"]); sis = lambda r: float(r["cost_sister"] <= r["cost_para"])
out = {}; allrows = []
for m in ORDER:
    rows = [r | {"antonym": None} for r in D[m]["rows"] if "sister" in r]
    allrows += rows
    diff = boot(rows, lambda r: ant(r) - sis(r))
    out[m] = {"diff": diff}
    print(f"{m:22} antonym-sister {100*diff[0]:.1f} [{100*diff[1]:.1f}, {100*diff[2]:.1f}] n={diff[3]}")
# antonym words are not stored in X10 rows; take them from the X3 stimuli
stim = {(it["anchor"], it["sentence"]): it["antonym"] for it in json.load(open(HERE.parent / "x3_sentence_study/outputs/stimuli_validated.json"))}
for r in allrows: r["antonym"] = stim[(r["anchor"], r["sentence"])]
zs = np.array([z(r["sister"], "en") for r in allrows]); za = np.array([z(r["antonym"], "en") for r in allrows])
print(f"median Zipf sister {np.median(zs):.2f}, antonym {np.median(za):.2f} (pooled over models, n={len(allrows)})")
matched = [r for r in allrows if abs(z(r["sister"], "en") - z(r["antonym"], "en")) <= 0.5]
pa = boot(matched, ant); ps = boot(matched, sis); pdiff = boot(matched, lambda r: ant(r) - sis(r))
pall = boot(allrows, lambda r: ant(r) - sis(r))
print(f"pooled all: antonym-sister {100*pall[0]:.1f} [{100*pall[1]:.1f}, {100*pall[2]:.1f}] n={pall[3]}")
print(f"pooled matched |dZipf|<=0.5: n={len(matched)} antonym {100*pa[0]:.1f} sister {100*ps[0]:.1f} diff {100*pdiff[0]:.1f} [{100*pdiff[1]:.1f}, {100*pdiff[2]:.1f}]")
out["zipf_median"] = {"sister": float(np.median(zs)), "antonym": float(np.median(za))}
out["pooled_all"] = pall; out["pooled_matched"] = {"antonym": pa, "sister": ps, "diff": pdiff}
(HERE / "outputs" / "posthoc_sisters.json").write_text(json.dumps(out, indent=1))
