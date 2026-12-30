"""Recomputes the Section 4 numbers from saved experiment rows and draws Figures 2 and 3.
Confidence intervals resample anchor words.
Run from experiments/:  uv run python ../paper/paper_numbers.py"""
import glob, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
rng = np.random.default_rng(20261214)

def load(exp):
    return {d["model"]: d["rows"] for d in (json.load(open(f)) for f in glob.glob(f"{exp}/outputs/*_rows.json"))}

def ci(rows, fn, B=10000):
    """Mean of fn in percent, with a 95% interval."""
    g = defaultdict(list)
    for r in rows: g[r["anchor"]].append(fn(r))
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    i = rng.integers(0, len(s), (B, len(s)))
    lo, hi = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    return 100 * s.sum() / n.sum(), 100 * lo, 100 * hi

show = lambda t: "%5.1f [%5.1f, %5.1f]" % t
ant = lambda r: float(r["cost_flip"] <= r["cost_para"])
rnd = lambda r: float(r["cost_rand"] <= r["cost_para"])
mr = lambda L: (lambda r: float(r[L][0] <= min(r[L][1:])))
X3, X4 = load("x3_sentence_study"), load("x4_leash_comparison")

print("4.1  MR antonym | MR random | difference | exact-OT MR | exact cost / paraphrase: antonym, random (medians)")
fig2 = []
for m in ORDER:
    a, b, d = ci(X3[m], ant), ci(X3[m], rnd), ci(X3[m], lambda r: ant(r) - rnd(r))
    e = ci(X3[m], lambda r: float(r["emd_flip"] <= r["emd_para"]))
    q = [np.median([r[k] / r["emd_para"] for r in X3[m]]) for k in ("emd_flip", "emd_rand")]
    print(f"{m:22}", " | ".join(map(show, (a, b, d, e))), "| %.2f %.2f" % tuple(q)); fig2.append((a, b))

print("4.2  OTPO weights, medians: antonym, paraphrase; 5th-95th percentile of their ratio")
for m in ORDER:
    w = np.array([(r["w_flip"], r["w_para"]) for r in X3[m] if "w_flip" in r])
    print(f"{m:22} %.3f %.3f | %.3f %.3f" % (*np.median(w, 0), *np.percentile(w[:, 0] / w[:, 1], [5, 95])))

print("4.3  MR KL | MR OT | KL - OT (positive: OT better)")
fig3 = []
for m in ORDER:
    k, o = ci(X4[m], mr("kl")), ci(X4[m], mr("ot"))
    print(f"{m:22}", show(k), "|", show(o), "|", show(ci(X4[m], lambda r: mr("kl")(r) - mr("ot")(r)))); fig3.append((k, o))
    if "wpr_0.01" in X4[m][0]: print("   WPR eps 0.01:", show(ci(X4[m], mr("wpr_0.01"))), " eps 0.1:", show(ci(X4[m], mr("wpr_0.1"))))
allr = [r for m in ORDER for r in X4[m]]
print("Pooled, post hoc      ", show(ci(allr, lambda r: mr("kl")(r) - mr("ot")(r))))

VIOLET, BLUE, ORANGE, INK, MUTED, GRID = "#6a4ce2", "#2a78d6", "#eb6834", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "pdf.fonttype": 42, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

# Orange is always the transport cost on antonyms.
def dots(data, names, path, xmax, chance, styles):
    fig, ax = plt.subplots(figsize=(5.4, 2.55))
    y = np.arange(len(ORDER))[::-1]
    for j, (name, color, mk) in enumerate(zip(names, *zip(*styles))):
        v = np.array([d[j] for d in data]); yy = y + (0.15 if j == 0 else -0.15)
        ax.hlines(yy, v[:, 1], v[:, 2], color=color, lw=1.6)
        ax.plot(v[:, 0], yy, mk, color=color, ms=6, mec="white", mew=0.8, label=name)
    ax.axvline(chance, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0.9)
    ax.text(chance, len(ORDER) - 0.42, "random ordering", ha="center", va="bottom", color=MUTED, fontsize=7.5)
    ax.set_yticks(y, ORDER); ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(ORDER) - 0.45)
    ax.set_xlabel("Misranking rate (%)"); ax.xaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handletextpad=0.3)
    fig.savefig(HERE / "figures" / path, bbox_inches="tight", metadata={"Author": None, "Creator": None, "CreationDate": None}); plt.close(fig)

CH = 100 * float(np.mean([1 / len(r["ot"]) for r in allr]))
print("Chance level: %.1f" % CH)
dots(fig2, ("Antonym substitution", "Random substitution"), "contextual_misranking.pdf", 62, CH, ((ORANGE, "o"), (BLUE, "s")))
dots(fig3, ("KL penalty", "Transport penalty"), "kl_vs_transport.pdf", 62, CH, ((VIOLET, "D"), (ORANGE, "o")))

print("4.2  WPR neighbourhoods: intervals by anchor word")
for f in sorted(glob.glob("x1_wpr_neighbourhood/outputs/*_triples.json")):
    d = json.load(open(f)); d = d if isinstance(d, list) else d["rows"]
    keys = [k for k, v in d[0].items() if isinstance(v, bool)]
    print(Path(f).name, len(d), "pairs", len({r["anchor"] for r in d}), "words", {k: show(ci(d, lambda r: float(r[k]))) for k in keys})

print("Appendix D: antonym MR | exact OT | frequency-matched | without spelling variants | negation (n)")
import difflib
X5 = {s["model"]: s for s in json.load(open("x5_frequency_check/outputs/summary.json"))["bpe"]}
for m in ORDER:
    ns = [r for r in X3[m] if difflib.SequenceMatcher(None, r["anchor"], r["best_synonym"]).ratio() < 0.8]
    ng = [r for r in X3[m] if "cost_neg" in r]
    mt = X5[m]
    print(f"{m:22}", show(ci(X3[m], lambda r: float(r["emd_flip"] <= r["emd_para"]))), "|", mt["n_matched"], show(tuple(100 * v for v in mt["matched"])),
          "|", len(ns), show(ci(ns, ant)), "|", len(ng), show(ci(ng, lambda r: float(r["cost_neg"] <= r["cost_para"]))))

print("Figure 1 example, exact OT relative to the paraphrase")
for m in ORDER:
    for r in X3[m]:
        if r["sentence"] == "the correct answer":
            print(f"{m:22} incorrect %.2f  right 1.00  random (%s) %.2f | entropic %.2f %.2f %.2f" % (r["emd_flip"] / r["emd_para"], r["random_word"], r["emd_rand"] / r["emd_para"], r["cost_flip"], r["cost_para"], r["cost_rand"]))

fig, ax = plt.subplots(figsize=(5.0, 1.45))
r = next(r for r in X3["Qwen3.5 4B"] if r["sentence"] == "the correct answer")
vals = [1.0, r["emd_flip"] / r["emd_para"], r["emd_rand"] / r["emd_para"]]
labels = ["the right answer  (paraphrase)", "the incorrect answer  (antonym)", f"the {r['random_word']} answer  (random word)"]
ax.barh([2, 1, 0], vals, height=0.55, color=["#9a9a9a", ORANGE, BLUE])
for y, v in zip((2, 1, 0), vals): ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=8.5)
ax.set_yticks([2, 1, 0], labels); ax.set_xlim(0, 1.6); ax.set_xticks([])
ax.set_xlabel("Transport cost from \u201cthe correct answer\u201d (paraphrase = 1)")
ax.tick_params(length=0)
for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
ax.spines["left"].set_color(MUTED)
fig.savefig(HERE / "figures" / "example.pdf", bbox_inches="tight", metadata={"Author": None, "Creator": None, "CreationDate": None})

# ---------------------------------------------------------------- revision (2026-12-15)
print("\nRevision: KL comparison is a probability ranking (Prop. 1); anchor probabilities")
for m in ORDER:
    rows = X4[m]
    same = np.mean([float(r["kl"][0] > min(r["kl"][1:])) == float(not (r["p_targets"][0] >= max(r["p_targets"][1:]))) for r in rows])
    pa = np.array([r["p_anchor"] for r in rows])
    print(f"{m:22} KL verdict = probability verdict: {100*same:.1f}% | median p_anchor {np.median(pa):.1e} | share p_anchor>0.1 {100*np.mean(pa>0.1):.1f}%")

PREFIXES = ("un", "in", "im", "il", "ir", "dis", "non")
def is_prefix_pair(a, b):
    return any(b == p + a or a == p + b for p in PREFIXES)
print("\nRevision: prefix antonyms (un-, in-, dis-, ...) vs other antonyms, MR (post hoc)")
for m in ORDER:
    pre = [r for r in X3[m] if is_prefix_pair(r["anchor"], r["antonym"])]
    oth = [r for r in X3[m] if not is_prefix_pair(r["anchor"], r["antonym"])]
    print(f"{m:22} prefix n={len(pre)} {show(ci(pre, ant))} | other n={len(oth)} {show(ci(oth, ant))}")

X7S = json.load(open("x7_reviewer_checks/outputs/summary.json"))
print("\nRevision X7: MR by measure (%), pairwise MR, chance")
for lab in X7S["per_model"][ORDER[0]]["measures"]:
    print(f"{lab:28}", " ".join("%5.1f" % (100 * X7S["per_model"][m]["measures"][lab]["mr"][0]) for m in ORDER))
print("pairwise A7                 ", " ".join("%5.1f" % (100 * X7S["per_model"][m]["measures"]["A7 entropic OT (paper)"]["pairwise"][0]) for m in ORDER))
print("chance                      ", " ".join("%5.1f" % (100 * X7S["per_model"][m]["measures"]["A7 entropic OT (paper)"]["chance"]) for m in ORDER))
for m in ORDER:
    t = X7S["per_model"][m]["transport"]; o = X7S["per_model"][m]["otpo"]
    print(f"{m:22} A4=A6 agreement {t['agreement']:.2f}, diagonal plan {100*t['diag_mass_share_1']:.0f}% | OTPO edited ratio {o['edited'][0]:.3f} [{o['edited'][1]:.3f}, {o['edited'][2]:.3f}]")
for m in ORDER:
    w = X7S["wpr"][m]; e = w["eps"]
    print(f"{m:22} WPR admit512 ant {100*w['admit_512']['antonym'][0]:.1f} syn {100*w['admit_512']['synonym'][0]:.1f} rnd {100*w['admit_512']['random'][0]:.1f}"
          f" | eps0.01 zero-share {100*e['0.01']['share_exact_zero']:.0f}% mean {e['0.01']['mean'][0]:.3f} | eps1.0 median {e['1.0']['median'][0]:.2f} | pairs {w['d2_pairs']}")
print("rules:", {k: X7S[k]["verdict"] for k in ("rule_transport", "rule_cosine", "rule_otpo", "rule_wpr_eps")})
print("frequency bands (pooled MR):", {k: {b: round(100 * v[0], 1) for b, v in d.items()} for k, d in json.load(open("x7_reviewer_checks/outputs/frequency_bands.json")).items()})

X8S = json.load(open("x8_realistic_prompts/outputs/summary.json"))
print("\nRevision X8 (answers to questions): MR [CI] | random | X3")
for m in ORDER:
    v = X8S["models"][m]
    print(f"{m:22} n={v['n']} {100*v['mr'][0]:.1f} [{100*v['mr'][1]:.1f}, {100*v['mr'][2]:.1f}] | {100*v['random'][0]:.1f} | {100*v['x3_mr']:.1f} | chance {100*v['chance']:.1f}")
print("pooled by domain:", {d: round(100 * v[0], 1) for d, v in X8S["pooled_by_domain"].items()}, X8S["rule"])
