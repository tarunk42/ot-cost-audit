"""X7 analysis: applies the frozen rules in README.md to the raw rows from modal_x7.py.
Run from experiments/:  uv run python x7_reviewer_checks/analyse_x7.py [outputs_dir]
CIs: bootstrap over anchor words (ratio of sums), 2,000 resamples, seed 20261214, as X5."""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else "outputs")
ORDER = ["Qwen3.5 0.8B", "Qwen3.5 4B", "Qwen2.5 7B Instruct", "OLMo 2 1B Instruct", "Phi-4 mini Instruct", "SmolLM3 3B"]
MEASURES = {"A1 input emb. Euclidean": "emb_euc", "A2 input emb. cosine": "emb_cos", "A3 edited-token state": "tok",
            "A4 position-aligned mean": "aligned", "A5 mean-pooled cosine": "pooled_cos", "A6 exact OT": "emd",
            "A7 entropic OT (paper)": "sink", "A8 entropic OT, cosine": "sink_cos", "A8 exact OT, cosine": "emd_cos",
            "C PLOT norm gap (input)": "plot_in", "C PLOT norm gap (output)": "plot_out"}


def rng():
    return np.random.default_rng(20261214)


def boot(rows, fn, R=None):
    """rows: list of dicts with 'anchor'; fn(row)->float or None. Ratio-of-sums bootstrap over anchors."""
    R = R or rng()
    g = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            g[r["anchor"]].append(v)
    if not g:
        return [None, None, None, 0]
    s = np.array([sum(v) for v in g.values()]); n = np.array([len(v) for v in g.values()])
    b = []
    for _ in range(2000):
        i = R.integers(0, len(s), len(s)); b.append(s[i].sum() / n[i].sum())
    return [float(s.sum() / n.sum()), *map(float, np.percentile(b, [2.5, 97.5])), int(n.sum())]


def boot_median(rows, fn):
    R = rng()
    g = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            g[r["anchor"]].append(v)
    if not g:
        return [None, None, None, 0]
    keys = list(g)
    allv = np.concatenate([g[k] for k in keys])
    b = []
    for _ in range(2000):
        i = R.integers(0, len(keys), len(keys)); b.append(np.median(np.concatenate([g[keys[j]] for j in i])))
    return [float(np.median(allv)), *map(float, np.percentile(b, [2.5, 97.5])), int(len(allv))]


def view(row, key, need_same=False):
    """antonym value and list of paraphrase values for one measure (None if unavailable)."""
    ed = row["edits"]
    ok = lambda e: e.get(key) is not None and (e["same_len"] or not need_same)
    ant = next((e for e in ed if e["kind"] == "antonym"), None)
    paras = [e[key] for e in ed if e["kind"] == "paraphrase" and ok(e)]
    if ant is None or not ok(ant) or not paras:
        return None
    rnd = next((e for e in ed if e["kind"] == "random"), None)
    return ant[key], paras, (rnd[key] if rnd is not None and ok(rnd) else None)


def mr(row, key, need_same=False):
    v = view(row, key, need_same)
    return None if v is None else float(v[0] <= min(v[1]))


def pairwise(row, key):
    v = view(row, key)
    return None if v is None else float(np.mean([v[0] <= p for p in v[1]]))


def chance(row, key):
    v = view(row, key)
    return None if v is None else 1 / (len(v[1]) + 1)


def main():
    abc = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(OUT / "*_abc.json")))}
    wpr = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(OUT / "*_wpr.json")))}
    x3 = {d["model"]: d for d in (json.load(open(f)) for f in glob.glob(str(HERE.parent / "x3_sentence_study/outputs/*_rows.json")))}
    models = [m for m in ORDER if m in abc]
    res = {"models": models, "per_model": {}}
    for m in models:
        rows = abc[m]["rows"]
        pm = {"n": len(rows)}
        # reproduction check: A7 antonym-vs-best-paraphrase equals X3's M1 per item
        x3r = {(r["sentence"], r["anchor"], r["antonym"]): r for r in x3[m]["rows"]} if m in x3 else {}
        rel, agree = [], []
        for r in rows:
            k = (r["sentence"], r["anchor"], r["antonym"])
            if k in x3r and view(r, "sink"):
                rel.append(abs(view(r, "sink")[0] - x3r[k]["cost_flip"]) / x3r[k]["cost_flip"])
                agree.append(mr(r, "sink") == float(x3r[k]["cost_flip"] <= x3r[k]["cost_para"]))
        # bf16 GPU kernels are not bit-deterministic across runs, so costs match to ~1e-3, not exactly.
        pm["x3_reproduced"] = {"matched_items": len(rel), "x3_n": len(x3r), "max_rel_cost_diff": float(max(rel)) if rel else None,
                               "verdict_agreement": float(np.mean(agree)) if agree else None}
        pm["measures"] = {lab: {"mr": boot(rows, lambda r, k=key: mr(r, k)),
                                "pairwise": boot(rows, lambda r, k=key: pairwise(r, k)),
                                "chance": boot(rows, lambda r, k=key: chance(r, k))[0]}
                          for lab, key in MEASURES.items()}
        # transport question: A4 vs A6 on the identical subset (equal length, same paraphrase set)
        sub = [r for r in rows if view(r, "aligned", True) and view(r, "emd", True)]
        a4 = lambda r: mr(r, "aligned", True); a6 = lambda r: mr(r, "emd", True)
        pm["transport"] = {"n": len(sub), "A4": boot(sub, a4), "A6": boot(sub, a6),
                           "diff_A4_minus_A6": boot(sub, lambda r: a4(r) - a6(r)),
                           "agreement": float(np.mean([a4(r) == a6(r) for r in sub])) if sub else None,
                           "diag_mass_median": float(np.median([e["diag"] for r in rows for e in r["edits"] if e.get("diag") is not None])),
                           "diag_mass_share_1": float(np.mean([e["diag"] > 1 - 1e-6 for r in rows for e in r["edits"] if e.get("diag") is not None]))}
        pm["agreement_with_A7"] = {lab: float(np.mean([mr(r, key) == mr(r, "sink") for r in rows if mr(r, key) is not None]))
                                   for lab, key in MEASURES.items()}
        # edit position (descriptive)
        third = lambda r: min(2, int(3 * r["crit"] / r["resp_len"]))
        pm["position"] = {str(t): boot([r for r in rows if third(r) == t], lambda r: mr(r, "sink")) for t in range(3)}
        pm["tokens_after"] = {lab: boot([r for r in rows if f(r["resp_len"] - r["crit"] - 1)], lambda r: mr(r, "sink"))
                              for lab, f in (("0-1", lambda n: n <= 1), ("2-4", lambda n: 2 <= n <= 4), ("5+", lambda n: n >= 5))}
        # Part B OTPO
        ot_rows = [r for r in rows if "otpo" in r]
        ratio = lambda v: (lambda r: r["otpo"][f"{v}_flip"] / r["otpo"][f"{v}_para"]
                           if r["otpo"].get(f"{v}_flip") is not None and r["otpo"].get(f"{v}_para") else None)
        pm["otpo"] = {v: boot_median(ot_rows, ratio(v)) for v in ("released", "edited", "suffix")}
        res["per_model"][m] = pm

    # ---- frozen rules
    def cnt(pred):
        return sum(1 for m in models if pred(res["per_model"][m]))
    t_little = cnt(lambda p: abs(p["transport"]["A4"][0] - p["transport"]["A6"][0]) <= 0.05 and p["transport"]["agreement"] >= 0.85)
    t_matters = cnt(lambda p: abs(p["transport"]["A4"][0] - p["transport"]["A6"][0]) > 0.05
                    and (p["transport"]["diff_A4_minus_A6"][1] > 0 or p["transport"]["diff_A4_minus_A6"][2] < 0))
    res["rule_transport"] = {"adds_little_models": t_little, "matters_models": t_matters,
                             "verdict": "TRANSPORT ADDS LITTLE" if t_little >= 4 else "TRANSPORT MATTERS" if t_matters >= 4 else "MIXED"}
    cos = lambda p: p["measures"]["A8 entropic OT, cosine"]["mr"]
    c_hold = cnt(lambda p: cos(p)[0] >= 0.25 and cos(p)[1] >= 0.15)
    c_abs = cnt(lambda p: cos(p)[0] < 0.10)
    res["rule_cosine"] = {"holds_models": c_hold, "absent_models": c_abs,
                          "verdict": "HOLDS UNDER COSINE" if c_hold >= 4 else "ABSENT UNDER COSINE" if c_abs >= 4 else "MIXED"}
    o_pos = cnt(lambda p: p["otpo"]["released"][1] <= 1 <= p["otpo"]["released"][2]
                and not (p["otpo"]["edited"][1] <= 1 <= p["otpo"]["edited"][2]))
    res["rule_otpo"] = {"models": o_pos, "verdict": "POSITION EXPLAINS EQUAL WEIGHTING" if o_pos >= 4 else "NOT SHOWN"}

    # ---- Part D
    res["wpr"] = {}
    rule_mute_med, rule_mute_mean, active = 0, 0, 0
    for m in [m for m in ORDER if m in wpr]:
        d1, d2 = wpr[m]["d1"], wpr[m]["d2"]
        R = rng()
        adm = lambda lab, k: boot(d1, lambda r: float(r[f"admit_{lab}"][str(k)]), R)
        w = {"d1_n": len(d1),
             "admit_512": {lab: adm(lab, 512) for lab in ("antonym", "synonym", "random")},
             "admit_by_k": {str(k): {lab: boot(d1, lambda r, k=k, lab=lab: float(r[f"admit_{lab}"][str(k)]))[0]
                                     for lab in ("antonym", "synonym", "random")} for k in (64, 128, 256, 512, 1024)},
             "antonym_minus_synonym_512": boot(d1, lambda r: float(r["admit_antonym"]["512"]) - float(r["admit_synonym"]["512"])),
             "median_rank": {lab: float(np.median([r[f"rank_{lab}"] for r in d1])) for lab in ("antonym", "synonym", "random")} if d1 else None}
        a, s, rr = w["admit_512"]["antonym"][0], w["admit_512"]["synonym"][0], w["admit_512"]["random"][0]
        w["x1_rule_met"] = bool(d1) and a >= 0.25 and a >= 20 * max(rr, 1e-9) and a >= 0.5 * s
        paired = [{"anchor": c["context"], **c} for c in d2 if c.get("pair")]
        w["d2_contexts"], w["d2_pairs"] = len(d2), len(paired)
        w["eps"] = {}
        for e in ("0.01", "0.03", "0.1", "0.3", "1.0", "0.01_it50"):
            disc = lambda c, e=e: c["eps"][e]["discount"]
            w["eps"][e] = {"median": boot_median(paired, disc), "mean": boot(paired, disc),
                           "share_exact_zero": float(np.mean([c["eps"][e]["discount"] == 0 for c in paired])) if paired else None,
                           "share_abs_below_0.01": float(np.mean([abs(c["eps"][e]["discount"] or 0) < 0.01 for c in paired])) if paired else None,
                           "deciles": [float(x) for x in np.percentile([c["eps"][e]["discount"] for c in paired if c["eps"][e]["discount"] is not None], range(0, 101, 10))] if paired else None}
        w["median_link_distance"] = float(np.median([c["median_link_distance"] for c in paired if c.get("median_link_distance")])) if paired else None

        def x1b(stat):
            d01 = w["eps"]["0.01"][stat]
            ctrl = any(w["eps"][e][stat][0] is not None and w["eps"][e][stat][0] > 0.2 and w["eps"][e][stat][1] > 0 for e in ("0.1", "1.0"))
            if d01[0] is not None and d01[0] > 0.2 and d01[1] > 0:
                return "GEOMETRY ACTIVE AT DEFAULT"
            if d01[0] is not None and -0.1 <= d01[0] <= 0.1 and -0.2 <= d01[1] and d01[2] <= 0.2 and ctrl:
                return "DEFAULT EPS MUTES GEOMETRY"
            return "INCONCLUSIVE"
        w["x1b_rule_median"], w["x1b_rule_mean"] = x1b("median"), x1b("mean")
        rule_mute_med += w["x1b_rule_median"] == "DEFAULT EPS MUTES GEOMETRY"
        rule_mute_mean += w["x1b_rule_mean"] == "DEFAULT EPS MUTES GEOMETRY"
        active += w["x1b_rule_median"] == "GEOMETRY ACTIVE AT DEFAULT"
        res["wpr"][m] = w
    res["rule_wpr_eps"] = {"mutes_median_models": rule_mute_med, "mutes_mean_models": rule_mute_mean, "active_models": active,
                           "verdict": "DEFAULT EPS MUTES GEOMETRY" if rule_mute_med >= 4 and rule_mute_mean >= 4
                           else "GEOMETRY ACTIVE" if active >= 4 else "MIXED"}
    res["x1_rule_models_met"] = sum(w["x1_rule_met"] for w in res["wpr"].values())
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))

    # ---- print
    pct = lambda v: "–" if v is None or v[0] is None else f"{100*v[0]:.1f} [{100*v[1]:.1f}, {100*v[2]:.1f}]"
    print("Reproduction of X3:", {m: res["per_model"][m]["x3_reproduced"] for m in models})
    print("\nMisranking rate by measure (chance in brackets after):")
    for lab in MEASURES:
        print(f"{lab:28s}", " | ".join(f"{100*res['per_model'][m]['measures'][lab]['mr'][0]:5.1f}" for m in models),
              "   chance", " ".join(f"{100*res['per_model'][m]['measures'][lab]['chance']:.0f}" for m in models))
    print("\nPairwise MR (A7):", [round(100 * res["per_model"][m]["measures"]["A7 entropic OT (paper)"]["pairwise"][0], 1) for m in models])
    for m in models:
        t = res["per_model"][m]["transport"]
        print(f"{m:22s} transport n={t['n']} A4 {pct(t['A4'])} A6 {pct(t['A6'])} agree {t['agreement']:.2f} diag=1 share {t['diag_mass_share_1']:.2f}")
    for m in models:
        o = res["per_model"][m]["otpo"]
        print(f"{m:22s} OTPO ratio released {o['released'][:3]} edited {o['edited'][:3]} suffix {o['suffix'][:3]}")
    for m, w in res["wpr"].items():
        print(f"{m:22s} D1 admit512 ant {pct(w['admit_512']['antonym'])} syn {pct(w['admit_512']['synonym'])} rnd {pct(w['admit_512']['random'])} X1rule {w['x1_rule_met']}")
        print("   D2", {e: (round(v['median'][0] or 0, 3), round(v['mean'][0] or 0, 3), round(v['share_exact_zero'] or 0, 2)) for e, v in w["eps"].items()},
              w["x1b_rule_median"], "/", w["x1b_rule_mean"])
    print("\nRULES:", json.dumps({k: res[k] for k in ("rule_transport", "rule_cosine", "rule_otpo", "rule_wpr_eps")}, indent=1),
          "X1 rule met in", res["x1_rule_models_met"], "models")


if __name__ == "__main__":
    main()
