"""X1 – WPR neighbourhood check. Design and frozen decision rule: README.md in this folder.

WPR's cost (aailab-kaist/wpr @ da78884, main_wpr.py): each token links to its k1 = 512 nearest tokens
(L2 on the reference model's input embeddings, self excluded), links are symmetrised, and transport is
only possible along links. Kernel = exp(-distance / 0.01).

Run from experiments/:  HF_HUB_OFFLINE=1 uv run python x1_wpr_neighbourhood/run_x1.py
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot_trap_audit"))
import run_pilot as p1  # noqa: E402  (reuse WordNet triples, embedding access, token ids)

K1 = 512
EPS = 0.01
SEED = 20261212
BOOT = 1000
CHUNK = 8192
QBATCH = 256
OUT = HERE / "outputs"
DASH = HERE.parents[1] / "dashboard" / "data" / "x1_wpr.json"


def radius_k(embed, vocab: int, ids: list[int]) -> np.ndarray:
    """Distance from each query token to its K1-th nearest *other* token (WPR drops the first hit = self)."""
    out = np.zeros(len(ids), dtype=np.float32)
    for qs in range(0, len(ids), QBATCH):
        q = p1.rows(embed, ids[qs : qs + QBATCH])
        qn = mx.sum(q * q, axis=1, keepdims=True)
        best = None
        for start in range(0, vocab, CHUNK):
            b = p1.rows(embed, list(range(start, min(start + CHUNK, vocab))))
            d = mx.sqrt(mx.maximum(qn + mx.sum(b * b, axis=1)[None, :] - 2 * q @ b.T, 0))
            cand = d if best is None else mx.concatenate([best, d], axis=1)
            best = mx.sort(cand, axis=1)[:, : K1 + 1]
            mx.eval(best)
        out[qs : qs + QBATCH] = np.array(best[:, K1])
    return out


def boot(x: np.ndarray, rng) -> list[float]:
    x = x.astype(float)
    if len(x) == 0:
        return [float("nan")] * 3
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(BOOT)]
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def triple_ids(tokenizer, triples):
    kept = []
    for anchor, antonym, synonyms in triples:
        a, b = p1.token_id(tokenizer, anchor), p1.token_id(tokenizer, antonym)
        syn = [(s, p1.token_id(tokenizer, s)) for s in synonyms]
        syn = [(s, t) for s, t in syn if t is not None and t not in (a, b)]
        if a is not None and b is not None and a != b and syn:
            kept.append((anchor, antonym, a, b, syn))
    rng = random.Random(SEED)
    pool = sorted({(w, t) for k in kept for w, t in [(k[0], k[2]), (k[1], k[3])]})
    rand = []
    for k in kept:
        while True:
            w, t = rng.choice(pool)
            if t not in (k[2], k[3]):
                rand.append((w, t))
                break
    return kept, rand


def analyse(name, embed_rows, radius_fn, kept, rand):
    """embed_rows(ids)->np.ndarray float32; radius_fn(ids)->np.ndarray."""
    A = embed_rows([k[2] for k in kept])
    T = embed_rows([k[3] for k in kept])
    R = embed_rows([t for _, t in rand])
    best_syn, best_tok, d_syn = [], [], []
    for i, k in enumerate(kept):
        S = embed_rows([t for _, t in k[4]])
        ds = np.linalg.norm(S - A[i], axis=1)
        j = int(ds.argmin())
        best_syn.append(k[4][j][0]); best_tok.append(k[4][j][1]); d_syn.append(float(ds[j]))
    d_ant = np.linalg.norm(T - A, axis=1)
    d_rnd = np.linalg.norm(R - A, axis=1)
    d_syn = np.array(d_syn)
    all_ids = sorted({k[2] for k in kept} | {k[3] for k in kept} | set(best_tok) | {t for _, t in rand})
    r = dict(zip(all_ids, radius_fn(all_ids)))
    ra = np.array([r[k[2]] for k in kept])
    adm = lambda d, other: (d <= ra) | (d <= np.array([r[t] for t in other]))
    in_ant = adm(d_ant, [k[3] for k in kept])
    in_syn = adm(d_syn, best_tok)
    in_rnd = adm(d_rnd, [t for _, t in rand])
    both = in_ant & in_syn
    ker = lambda d: np.exp(-d.astype(np.float32) / np.float32(EPS))
    rng = np.random.default_rng(SEED)
    res = {
        "model": name, "n_triples": len(kept),
        "admit_antonym": boot(in_ant, rng), "admit_best_synonym": boot(in_syn, rng), "admit_random": boot(in_rnd, rng),
        "n_both_admitted": int(both.sum()),
        "antonym_cheaper_when_both": boot((d_ant < d_syn)[both], rng),
        "kernel_nonzero_f32": {"antonym": float((ker(d_ant[in_ant]) > 0).mean()) if in_ant.any() else None,
                               "synonym": float((ker(d_syn[in_syn]) > 0).mean()) if in_syn.any() else None},
        "kernel_ge_1e-16": {"antonym": float((ker(d_ant[in_ant]) >= 1e-16).mean()) if in_ant.any() else None,
                            "synonym": float((ker(d_syn[in_syn]) >= 1e-16).mean()) if in_syn.any() else None},
        "median_distance": {"antonym": float(np.median(d_ant)), "best_synonym": float(np.median(d_syn)),
                            "random": float(np.median(d_rnd)), "k1_radius": float(np.median(ra))},
    }
    rows = [{"anchor": k[0], "antonym": k[1], "best_synonym": best_syn[i], "d_antonym": float(d_ant[i]),
             "d_synonym": float(d_syn[i]), "radius_anchor": float(ra[i]), "antonym_admitted": bool(in_ant[i]),
             "synonym_admitted": bool(in_syn[i])} for i, k in enumerate(kept)]
    return res, rows


def decide(models: list[dict]) -> dict:
    ok = [m["admit_antonym"][0] >= 0.25 and m["admit_antonym"][0] >= 20 * max(m["admit_random"][0], 1e-9)
          and m["admit_antonym"][0] >= 0.5 * m["admit_best_synonym"][0] for m in models]
    low = [m["admit_antonym"][0] < 0.05 for m in models]
    verdict = "WPR TRAP CONFIRMED" if sum(ok) >= 2 else "NO TRAP" if sum(low) >= 2 else "MIXED"
    muted = [m["kernel_nonzero_f32"]["antonym"] is not None and m["kernel_nonzero_f32"]["synonym"] is not None
             and m["kernel_nonzero_f32"]["antonym"] < 0.1 and m["kernel_nonzero_f32"]["synonym"] < 0.1 for m in models]
    return {"verdict": verdict, "criteria_met_per_model": ok, "default_eps_mutes_neighbourhood": sum(muted) >= 2}


def main():
    OUT.mkdir(exist_ok=True)
    triples = p1.wordnet_triples()
    models, ids_for_bf16 = [], None
    for name, repo in p1.MODELS:
        print(f"→ {name}")
        model, tok = load(repo)
        embed = p1.embedding_layer(model)
        vocab = int(embed.weight.shape[0])
        kept, rand = triple_ids(tok, triples)
        res, rows = analyse(name, lambda ids: np.array(p1.rows(embed, ids)), lambda ids: radius_k(embed, vocab, ids), kept, rand)
        res["repo"], res["vocab_size"] = repo, vocab
        models.append(res)
        (OUT / f"{repo.split('/')[-1]}_triples.json").write_text(json.dumps(rows, indent=1))
        print("  ", {k: (round(v[0], 3) if isinstance(v, list) else v) for k, v in res.items() if k.startswith("admit") or k.startswith("kernel") or k == "antonym_cheaper_when_both"})
        if repo == "mlx-community/Qwen3.5-0.8B-4bit":
            ids_for_bf16 = {"kept": [[k[0], k[1], k[2], k[3], [[s, t] for s, t in k[4]]] for k in kept],
                            "rand": [[w, t] for w, t in rand]}
        del model, embed
        mx.clear_cache()
    (OUT / "qwen08_ids_for_bf16.json").write_text(json.dumps(ids_for_bf16))
    summary = {"meta": {"experiment": "x1_wpr_neighbourhood", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "wpr_code": "aailab-kaist/wpr @ da78884", "k1": K1, "epsilon": EPS, "seed": SEED},
               "models": models, "decision": decide(models)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    DASH.write_text(json.dumps(summary, indent=1))
    print("Decision:", json.dumps(summary["decision"]))


if __name__ == "__main__":
    main()
