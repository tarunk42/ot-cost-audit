"""Pilot 2: do last-layer (OTPO-style) costs still treat meaning flips as cheap?

Frozen design, decision rule and implementation notes: see README.md in this folder.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run python pilot_sentence_audit/run_pilot2.py
"""

from __future__ import annotations

import csv
import os
import gc
import json
import random
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np
import ot
from mlx_lm import load
from nltk.corpus import wordnet as wn

warnings.filterwarnings("ignore")

MODELS = [
    ("Gemma 3 270M (4-bit)", "mlx-community/gemma-3-270m-it-4bit"),
    ("Qwen3.5 0.8B (4-bit)", "mlx-community/Qwen3.5-0.8B-4bit"),
    ("Qwen3.5 4B (8-bit)", "mlx-community/Qwen3.5-4B-8bit"),
]
SEED = 20261213
BOOTSTRAP = 1000
USER_PROMPT = "Write one sentence."
AUX = re.compile(r"\b(is|are|was|were|can|will|should|do|does)\b")
OTPO_EPS1 = 1.0
OTPO_EPS2_SWEEP = (0.2, 1.0, 5.0)
MAX_SENTENCES = int(os.environ.get("PILOT_MAX", 800))

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
DASH_PATH = HERE.parents[1] / "dashboard" / "data" / "pilot_sentences.json"


def plain(w: str) -> bool:
    return w.isalpha() and w.islower()


def sentence_items() -> list[dict]:
    """One item per (synset example, anchor lemma with an antonym in that synset)."""
    items, seen = [], set()
    for synset in wn.all_synsets():
        examples = synset.examples()
        if not examples:
            continue
        names = [l.name() for l in synset.lemmas()]
        for lemma in synset.lemmas():
            anchor = lemma.name()
            antonyms = [a.name() for a in lemma.antonyms() if plain(a.name())]
            if not plain(anchor) or not antonyms:
                continue
            synonyms = sorted({n for n in names if plain(n) and n != anchor} - set(antonyms))
            for ex in examples:
                text = ex.strip()
                match = re.search(rf"(?<=\s)\b{anchor}\b", text)
                if not match or (text, anchor) in seen:
                    continue
                seen.add((text, anchor))
                items.append({"sentence": text, "anchor": anchor, "antonym": antonyms[0],
                              "synonyms": synonyms, "span": match.span()})
    return items


def swap(text: str, span: tuple[int, int], word: str) -> str:
    return text[: span[0]] + word + text[span[1]:]


def negate(text: str) -> str | None:
    if re.search(r"\bnot\b|n't", text):
        return None
    m = AUX.search(text)
    return None if not m else text[: m.end()] + " not" + text[m.end():]


class Encoder:
    def __init__(self, repo: str):
        self.model, self.tok = load(repo)
        self.hf = getattr(self.tok, "_tokenizer", self.tok)
        chat = [{"role": "user", "content": USER_PROMPT}]
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        try:
            self.prefix = self.tok.apply_chat_template(chat, enable_thinking=False, **kwargs)
        except TypeError:
            self.prefix = self.tok.apply_chat_template(chat, **kwargs)
        self.prefix_ids = self.hf.encode(self.prefix, add_special_tokens=False)

    def single(self, word: str) -> int | None:
        ids = self.hf.encode(" " + word, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def states(self, sentence: str) -> tuple[np.ndarray, list[int]] | None:
        ids = self.hf.encode(self.prefix + sentence, add_special_tokens=False)
        if ids[: len(self.prefix_ids)] != self.prefix_ids:
            return None
        h = self.model.model(mx.array([ids]))[0].astype(mx.float32)
        resp = ids[len(self.prefix_ids):]
        return np.array(h[len(self.prefix_ids):]), resp

    def close(self) -> None:
        del self.model
        gc.collect()
        mx.clear_cache()


def entropic_cost(a: np.ndarray, b: np.ndarray, eps: float) -> tuple[float, float]:
    M = ot.dist(a, b, metric="euclidean")
    wa, wb = np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b))
    return float(ot.sinkhorn2(wa, wb, M, eps, method="sinkhorn_stabilized", numItermax=2000)), \
        float(ot.emd2(wa, wb, M))


def otpo_weights(hc: np.ndarray, hr: np.ndarray, eps2: float, scale: float) -> np.ndarray:
    """Rejected-side OTPO weights ω_r = (Γᵀ1 / |Γ|) τ (Eq. 10), for a given cost scale."""
    M = ot.dist(hc, hr, metric="euclidean") / scale
    G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(hc)), np.ones(len(hr)), M, OTPO_EPS1, eps2,
                                          method="sinkhorn_stabilized", numItermax=2000)
    total = G.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(len(hr), np.nan)
    return G.sum(axis=0) / total * min(len(hc), len(hr))


def bootstrap(values, rng) -> list[float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float("nan")] * 3
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOTSTRAP)]
    return [float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def audit_model(name: str, repo: str, items: list[dict]) -> dict:
    enc = Encoder(repo)
    rng_py = random.Random(SEED)
    usable = []
    for it in items:
        a, f = enc.single(it["anchor"]), enc.single(it["antonym"])
        syn = [s for s in it["synonyms"] if enc.single(s) is not None]
        if a is not None and f is not None and a != f and syn:
            usable.append({**it, "syn_ok": syn, "id_anchor": a, "id_flip": f})
    rng_py.shuffle(usable)
    usable = usable[:MAX_SENTENCES]
    pool = sorted({w for it in usable for w in [it["anchor"], it["antonym"]] + it["syn_ok"]})

    # One cost scale per model: median token distance over a sample of original sentences.
    sample = [enc.states(it["sentence"]) for it in usable[:60]]
    dists = [ot.dist(s[0], s[0]).ravel() for s in sample if s is not None]
    scale = float(np.median(np.concatenate(dists)[np.concatenate(dists) > 0]))
    eps = 0.05 * scale

    rows = []
    for it in usable:
        orig = enc.states(it["sentence"])
        if orig is None:
            continue
        h0, ids0 = orig
        try:
            crit = ids0.index(it["id_anchor"])
        except ValueError:
            continue
        rec = {"sentence": it["sentence"], "anchor": it["anchor"], "antonym": it["antonym"]}

        para = []
        for s in it["syn_ok"]:
            st = enc.states(swap(it["sentence"], it["span"], s))
            if st is not None:
                para.append((s, st))
        flip = enc.states(swap(it["sentence"], it["span"], it["antonym"]))
        rand_word = rng_py.choice([w for w in pool if w not in (it["anchor"], it["antonym"])])
        rand = enc.states(swap(it["sentence"], it["span"], rand_word))
        if not para or flip is None or rand is None:
            continue

        para_costs = [(s, *entropic_cost(h0, st[0], eps), st) for s, st in para]
        best = min(para_costs, key=lambda x: x[1])
        rec.update(best_synonym=best[0], cost_para=best[1], emd_para=min(p[2] for p in para_costs))
        rec["cost_flip"], rec["emd_flip"] = entropic_cost(h0, flip[0], eps)
        rec["cost_rand"], rec["emd_rand"] = entropic_cost(h0, rand[0], eps)

        neg_text = negate(it["sentence"])
        neg = enc.states(neg_text) if neg_text else None
        if neg is not None:
            rec["cost_neg"], rec["emd_neg"] = entropic_cost(h0, neg[0], eps)

        # P3: critical-token distance in context (same position: one-token swaps keep alignment).
        if len(flip[1]) == len(ids0):
            rec["tokdist_flip"] = float(np.linalg.norm(h0[crit] - flip[0][crit]))
            rec["tokdist_para"] = min(float(np.linalg.norm(h0[crit] - st[0][crit]))
                                      for _, st in para if len(st[1]) == len(ids0))

            # P4: OTPO weight on the flipped token (chosen = original, rejected = flip).
            for e2 in OTPO_EPS2_SWEEP:
                for tag, sc in (("raw", 1.0), ("scaled", scale)):
                    w = otpo_weights(h0, flip[0], e2, sc)
                    rec[f"w_flip_{tag}_{e2}"] = float(w[crit] / np.nanmean(w))
                    wp = otpo_weights(h0, best[3][0], e2, sc)
                    rec[f"w_para_{tag}_{e2}"] = float(wp[crit] / np.nanmean(wp))
        rows.append(rec)

    enc.close()
    r = np.random.default_rng(SEED)
    arr = lambda k: np.array([x[k] for x in rows if k in x and np.isfinite(x[k])])
    has = lambda *ks: [x for x in rows if all(k in x for k in ks)]
    p1 = [x["cost_flip"] <= x["cost_para"] for x in rows]
    p2 = [x["cost_neg"] <= x["cost_para"] for x in has("cost_neg")]
    p3 = [x["tokdist_flip"] <= x["tokdist_para"] for x in has("tokdist_flip")]
    ctrl = [x["cost_rand"] <= x["cost_para"] for x in rows]
    p1_emd = [x["emd_flip"] <= x["emd_para"] for x in rows]
    p2_emd = [x["emd_neg"] <= x["emd_para"] for x in has("emd_neg")]
    p4 = {}
    for e2 in OTPO_EPS2_SWEEP:
        for tag in ("raw", "scaled"):
            wf, wp = arr(f"w_flip_{tag}_{e2}"), arr(f"w_para_{tag}_{e2}")
            p4[f"{tag}_eps2_{e2}"] = {
                "median_rel_weight_flip": float(np.median(wf)) if len(wf) else None,
                "median_rel_weight_para": float(np.median(wp)) if len(wp) else None,
                "share_flip_below_1": float(np.mean(wf < 1)) if len(wf) else None,
                "n": int(len(wf)),
            }
    summary = {
        "model": name, "repo": repo, "n_sentences": len(rows), "n_negation": len(p2),
        "n_token_aligned": len(p3), "cost_scale_median_token_distance": scale, "epsilon": eps,
        "P1_flip_trap": bootstrap(p1, r), "P2_negation_trap": bootstrap(p2, r),
        "P3_token_trap": bootstrap(p3, r), "random_control": bootstrap(ctrl, r),
        "P1_flip_trap_exact_ot": bootstrap(p1_emd, r), "P2_negation_trap_exact_ot": bootstrap(p2_emd, r),
        "median_cost_ratio_flip_over_para": float(np.median(arr("cost_flip") / arr("cost_para"))),
        "median_cost_ratio_neg_over_para": float(np.median([x["cost_neg"] / x["cost_para"] for x in has("cost_neg")])) if p2 else None,
        "P4_otpo_weights": p4,
        "examples": sorted(has("cost_neg"), key=lambda x: x["cost_neg"] / x["cost_para"])[:12],
    }
    slug = repo.split("/")[-1]
    keys = sorted({k for x in rows for k in x})
    with open(OUT_DIR / f"{slug}_sentences.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for ex in summary["examples"]:
        ex["negated"] = negate(ex["sentence"])
        for k in list(ex):
            if k.startswith(("w_", "emd_", "tokdist")):
                ex.pop(k)
    return summary


def decide(results: list[dict]) -> dict:
    p1 = [r["P1_flip_trap"][0] for r in results]
    p2 = [r["P2_negation_trap"][0] for r in results]
    go = sum(max(a, b) >= 0.30 for a, b in zip(p1, p2)) >= 2
    no_go = all(a < 0.15 and b < 0.15 for a, b in zip(p1, p2))
    return {"verdict": "GO" if go else ("NO-GO" if no_go else "AMBIGUOUS"),
            "P1": p1, "P2": p2,
            "rule": "GO if P1 or P2 >= 30% in >=2 of 3 models; NO-GO if P1 and P2 < 15% in all "
                    "models (last layer, Euclidean, entropic OT)."}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = sentence_items()
    print(f"WordNet sentence items: {len(items)}")
    results = []
    for name, repo in MODELS:
        print(f"→ {name}")
        s = audit_model(name, repo, items)
        print(f"   n={s['n_sentences']} (neg {s['n_negation']}), P1 {s['P1_flip_trap'][0]:.1%}, "
              f"P2 {s['P2_negation_trap'][0]:.1%}, P3 {s['P3_token_trap'][0]:.1%}, "
              f"random {s['random_control'][0]:.1%}")
        results.append(s)
    payload = {
        "meta": {"experiment": "pilot_sentence_audit",
                 "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "source": "WordNet usage examples; one-word edits", "items": len(items),
                 "seed": SEED, "prompt": USER_PROMPT},
        "decision": decide(results), "models": results,
    }
    text = json.dumps(payload, indent=1, default=float)
    (OUT_DIR / "summary.json").write_text(text)
    DASH_PATH.write_text(text)
    print(f"Decision: {payload['decision']['verdict']}")


if __name__ == "__main__":
    main()
