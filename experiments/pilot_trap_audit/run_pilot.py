"""Pilot: are antonyms as close as synonyms in LLM input-embedding tables?

Pre-registered design and decision rule: see README.md in this folder.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run python pilot_trap_audit/run_pilot.py
"""

from __future__ import annotations

import csv
import gc
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from nltk.corpus import wordnet as wn

MODELS = [
    ("Gemma 3 270M (4-bit)", "mlx-community/gemma-3-270m-it-4bit"),
    ("Qwen3.5 0.8B (4-bit)", "mlx-community/Qwen3.5-0.8B-4bit"),
    ("Qwen3.5 4B (8-bit)", "mlx-community/Qwen3.5-4B-8bit"),
]
SEED = 20261212
BOOTSTRAP = 1000
CHUNK = 8192
NEAREST_K = (10, 50, 100)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
DASH_PATH = HERE.parents[1] / "dashboard" / "data" / "pilot_traps.json"


def wordnet_triples() -> list[tuple[str, str, list[str]]]:
    """(anchor, antonym, synonyms) from WordNet; plain lowercase alphabetic words only."""
    plain = lambda w: w.isalpha() and w.islower()
    seen: dict[tuple[str, str], set[str]] = {}
    for synset in wn.all_synsets():
        names = [l.name() for l in synset.lemmas()]
        for lemma in synset.lemmas():
            anchor = lemma.name()
            if not plain(anchor):
                continue
            synonyms = {n for n in names if plain(n) and n != anchor}
            for ant in lemma.antonyms():
                antonym = ant.name()
                if plain(antonym) and antonym != anchor:
                    seen.setdefault((anchor, antonym), set()).update(synonyms - {antonym})
    return [(a, b, sorted(s)) for (a, b), s in sorted(seen.items()) if s]


def embedding_layer(model):
    for path in ("model.embed_tokens", "language_model.model.embed_tokens"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not find the input embedding layer")


def token_id(tokenizer, word: str) -> int | None:
    hf = getattr(tokenizer, "_tokenizer", tokenizer)
    ids = hf.encode(" " + word, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def rows(embed, ids) -> mx.array:
    return embed(mx.array(ids)).astype(mx.float32)


def count_closer(embed, vocab: int, anchors: mx.array, thresholds: dict[str, mx.array],
                 metric: str) -> dict[str, np.ndarray]:
    """For each anchor and each threshold distance, count vocabulary tokens strictly closer."""
    counts = {k: mx.zeros(anchors.shape[0], dtype=mx.int32) for k in thresholds}
    a_norm = mx.sum(anchors * anchors, axis=1, keepdims=True)
    a_unit = anchors / mx.sqrt(a_norm)
    for start in range(0, vocab, CHUNK):
        block = rows(embed, list(range(start, min(start + CHUNK, vocab))))
        if metric == "euclidean":
            b_norm = mx.sum(block * block, axis=1)[None, :]
            dist = mx.sqrt(mx.maximum(a_norm + b_norm - 2 * anchors @ block.T, 0))
        else:
            b_unit = block / mx.sqrt(mx.sum(block * block, axis=1, keepdims=True) + 1e-12)
            dist = 1 - a_unit @ b_unit.T
        for k, thr in thresholds.items():
            counts[k] = counts[k] + mx.sum(dist < thr[:, None], axis=1).astype(mx.int32)
        mx.eval(*counts.values())
    return {k: np.array(v) for k, v in counts.items()}


def distance(x: np.ndarray, y: np.ndarray, metric: str) -> np.ndarray:
    if metric == "euclidean":
        return np.linalg.norm(x - y, axis=-1)
    xn = x / np.linalg.norm(x, axis=-1, keepdims=True)
    yn = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return 1 - np.sum(xn * yn, axis=-1)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = values.astype(float)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(BOOTSTRAP)]
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def audit_model(name: str, repo: str, triples) -> dict:
    model, tokenizer = load(repo)
    embed = embedding_layer(model)
    vocab = int(embed.weight.shape[0])

    kept = []
    for anchor, antonym, synonyms in triples:
        a, b = token_id(tokenizer, anchor), token_id(tokenizer, antonym)
        syn = [(s, token_id(tokenizer, s)) for s in synonyms]
        syn = [(s, t) for s, t in syn if t is not None and t not in (a, b)]
        if a is not None and b is not None and a != b and syn:
            kept.append((anchor, antonym, a, b, syn))

    # Random control words: single-token plain words drawn from the anchors' own pool.
    rng_py = random.Random(SEED)
    pool = sorted({(w, t) for k in kept for w, t in [(k[0], k[2]), (k[1], k[3])]})

    result = {"model": name, "repo": repo, "vocab_size": vocab, "n_triples": len(kept), "metrics": {}}
    rows_out = []
    anchor_vecs = np.array(rows(embed, [k[2] for k in kept]))
    ant_vecs = np.array(rows(embed, [k[3] for k in kept]))
    rand_choice = []
    for k in kept:
        while True:
            w, t = rng_py.choice(pool)
            if t not in (k[2], k[3]):
                rand_choice.append((w, t))
                break
    rand_vecs = np.array(rows(embed, [t for _, t in rand_choice]))

    for metric in ("euclidean", "cosine"):
        d_ant = distance(anchor_vecs, ant_vecs, metric)
        d_rand = distance(anchor_vecs, rand_vecs, metric)
        d_syn_best, d_syn_med, best_syn = [], [], []
        for i, k in enumerate(kept):
            sv = np.array(rows(embed, [t for _, t in k[4]]))
            ds = distance(anchor_vecs[i][None, :], sv, metric)
            d_syn_best.append(ds.min())
            d_syn_med.append(np.median(ds))
            best_syn.append(k[4][int(ds.argmin())][0])
        d_syn_best, d_syn_med = np.array(d_syn_best), np.array(d_syn_med)

        closer = count_closer(
            embed, vocab, mx.array(anchor_vecs),
            {"antonym": mx.array(d_ant), "synonym": mx.array(d_syn_best)}, metric,
        )
        # Counts include the anchor itself (distance 0), so count == rank (1 = nearest other token).
        rank_ant, rank_syn = closer["antonym"], closer["synonym"]

        trap_strict = d_ant <= d_syn_best
        trap_typical = d_ant <= d_syn_med
        rand_beats_syn = d_rand <= d_syn_best
        rng = np.random.default_rng(SEED)
        summary = {
            "trap_strict": bootstrap_ci(trap_strict, rng),
            "trap_typical": bootstrap_ci(trap_typical, rng),
            "random_control": bootstrap_ci(rand_beats_syn, rng),
            "median_rank_antonym": float(np.median(rank_ant)),
            "median_rank_best_synonym": float(np.median(rank_syn)),
            "antonym_in_nearest": {str(k): float(np.mean(rank_ant <= k)) for k in NEAREST_K},
            "rank_antonym_hist": np.histogram(np.log10(np.maximum(rank_ant, 1)),
                                              bins=np.arange(0, 6.01, 0.5))[0].tolist(),
        }
        result["metrics"][metric] = summary
        for i, k in enumerate(kept):
            if metric == "euclidean":
                rows_out.append({"anchor": k[0], "antonym": k[1]})
            r = rows_out[i]
            r.update({
                f"{metric}_best_synonym": best_syn[i],
                f"{metric}_d_antonym": round(float(d_ant[i]), 5),
                f"{metric}_d_best_synonym": round(float(d_syn_best[i]), 5),
                f"{metric}_rank_antonym": int(rank_ant[i]),
                f"{metric}_rank_best_synonym": int(rank_syn[i]),
                f"{metric}_trap_strict": bool(trap_strict[i]),
            })

    slug = repo.split("/")[-1]
    with open(OUT_DIR / f"{slug}_triples.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    worst = sorted(rows_out, key=lambda r: r["euclidean_rank_antonym"])[:15]
    result["closest_antonyms"] = [
        {"anchor": r["anchor"], "antonym": r["antonym"], "rank": r["euclidean_rank_antonym"],
         "best_synonym": r["euclidean_best_synonym"], "rank_synonym": r["euclidean_rank_best_synonym"]}
        for r in worst
    ]

    del model, embed
    gc.collect()
    mx.clear_cache()
    return result


def decide(results: list[dict]) -> dict:
    strict = [r["metrics"]["euclidean"]["trap_strict"][0] for r in results]
    ranks = [r["metrics"]["euclidean"]["median_rank_antonym"] for r in results]
    go = sum(s >= 0.30 for s in strict) >= 2 and sum(k <= 100 for k in ranks) >= 2
    no_go = all(s < 0.15 for s in strict)
    verdict = "GO" if go else ("NO-GO" if no_go else "AMBIGUOUS")
    return {"verdict": verdict, "strict_rates": strict, "median_ranks": ranks,
            "rule": "GO if strict trap rate >= 30% in >=2 models and median antonym rank <= 100 "
                    "in >=2 models (Euclidean); NO-GO if strict rate < 15% in all models."}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    triples = wordnet_triples()
    print(f"WordNet triples: {len(triples)}")
    results = []
    for name, repo in MODELS:
        print(f"→ {name}")
        r = audit_model(name, repo, triples)
        e = r["metrics"]["euclidean"]
        print(f"   triples {r['n_triples']}, strict trap {e['trap_strict'][0]:.1%}, "
              f"typical {e['trap_typical'][0]:.1%}, random {e['random_control'][0]:.1%}, "
              f"median antonym rank {e['median_rank_antonym']:.0f}")
        results.append(r)
    payload = {
        "meta": {
            "experiment": "pilot_trap_audit",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "WordNet antonyms (direct) and same-synset synonyms",
            "wordnet_triples": len(triples),
            "seed": SEED,
        },
        "decision": decide(results),
        "models": results,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(payload, indent=1))
    DASH_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Decision: {payload['decision']['verdict']}")


if __name__ == "__main__":
    main()
