"""X5 – does X3's misranking survive matching on word frequency? Rule: README.md. Run from experiments/."""
import glob, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from nltk.corpus import wordnet as wn
from transformers import AutoTokenizer

HERE = Path(__file__).parent
rng = np.random.default_rng(20261214)
snap = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3.5-0.8B-4bit/snapshots/*"))[0]
tok = AutoTokenizer.from_pretrained(snap)

def r_bpe(w):
    ids = tok.encode(" " + w, add_special_tokens=False)
    return math.log2(ids[0] + 1) if len(ids) == 1 else None

def r_wn(w):
    w = w.lower()
    return -math.log2(1 + sum(l.count() for s in wn.synsets(w) for l in s.lemmas() if l.name().lower() == w))

def boot(rows, fn):
    if not rows: return [None] * 3
    g = defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    b = []
    for _ in range(2000):
        i = rng.integers(0, len(s), len(s)); b.append(s[i].sum() / n[i].sum())
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5]))]

m1 = lambda r: float(r["cost_flip"] <= r["cost_para"])
marg = lambda r: m1(r) - float(r["cost_rand"] <= r["cost_para"])
fvr = lambda r: float(r["cost_flip"] < r["cost_rand"])
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
X3 = {d["model"]: d["rows"] for d in (json.load(open(f)) for f in glob.glob("x3_sentence_study/outputs/*_rows.json"))}
X4 = {d["model"]: d["rows"] for d in (json.load(open(f)) for f in glob.glob("x4_leash_comparison/outputs/*_rows.json"))}
out = {}
for name, R in (("bpe", r_bpe), ("wordnet", r_wn)):
    res = []
    for m in ORDER:
        rows = []
        for r in X3[m]:
            f, p, q = R(r["antonym"]), R(r["best_synonym"]), R(r["random_word"])
            if f is not None and p is not None: rows.append({**r, "gap": p - f, "rgap": None if q is None else q - f})
        mt = [r for r in rows if abs(r["gap"]) <= 1]
        hard = [r for r in rows if r["gap"] <= 0]
        mr = [r for r in rows if r["rgap"] is not None and abs(r["rgap"]) <= 1]
        x4 = []
        for r in X4[m]:
            f = R(r["antonym"]); ps = [R(p) for p in r["paraphrases"]]
            if f is not None and None not in ps and abs(min(ps) - f) <= 1: x4.append(r)
        aw = lambda L: (lambda r: float(r[L][0] > min(r[L][1:])))
        res.append({"model": m, "n_all": len(rows), "share_para_rarer": float(np.mean([r["gap"] > 0 for r in rows])),
                    "median_gap": float(np.median([r["gap"] for r in rows])), "full": boot(rows, m1),
                    "n_matched": len(mt), "words_matched": len({r["anchor"] for r in mt}), "matched": boot(mt, m1), "matched_margin": boot(mt, marg),
                    "n_antonym_rarer": len(hard), "antonym_rarer": boot(hard, m1),
                    "n_rand_matched": len(mr), "antonym_cheaper_than_random": boot(mr, fvr),
                    "x4_n": len(x4), "x4_ot": boot(x4, aw("ot")), "x4_kl": boot(x4, aw("kl"))})
    out[name] = res
P = out["bpe"]
ratio = float(np.mean([s["matched"][0] / s["full"][0] for s in P]))
above = sum(s["matched_margin"][1] > 0 for s in P); big = sum(s["n_matched"] >= 80 for s in P)
incl = sum(s["matched_margin"][1] <= 0 and s["n_matched"] >= 80 for s in P)
v = ("UNDERPOWERED" if big <= 3 else "HOLDS" if ratio >= .8 and above >= 4 else
     "EXPLAINED BY RARITY" if ratio < .5 or incl >= 4 else "WEAKENED")
out["decision"] = {"verdict": v, "mean_ratio": ratio, "margin_above_0": above, "models_with_80_matched": big}
(HERE / "outputs").mkdir(exist_ok=True)
(HERE / "outputs/summary.json").write_text(json.dumps(out, indent=1))
f3 = lambda x: "–" if x[0] is None else "%.1f [%.1f, %.1f]" % tuple(100 * y for y in x)
for k in ("bpe", "wordnet"):
    print("==", k)
    for s in out[k]:
        print(s["model"], "n", s["n_all"], "para rarer %.0f%%" % (100 * s["share_para_rarer"]), "gap %.2f" % s["median_gap"], "| full", f3(s["full"]),
              "| matched n", s["n_matched"], s["words_matched"], f3(s["matched"]), "margin", f3(s["matched_margin"]), "| ant rarer n", s["n_antonym_rarer"], f3(s["antonym_rarer"]),
              "| <random n", s["n_rand_matched"], f3(s["antonym_cheaper_than_random"]), "| X4 n", s["x4_n"], "OT", f3(s["x4_ot"]), "KL", f3(s["x4_kl"]))
print(out["decision"])
