"""P4 re-run with OTPO's released implementation (github.com/Mimasss2/OTPO, commit fb909ae).

Differences from our first re-implementation, taken from scripts/otpo_trainer.py:
- cost = cdist(h_c, h_r) + 1e-6, then divided by its maximum element if that exceeds 1;
- the representation used to weight response token t is the last-layer state at position t-1
  (`last_layer_repr[:, :-1, :]` aligned with `labels[:, 1:]`), i.e. the state that predicts t;
- POT `sinkhorn_unbalanced(a=1, b=1, cost, reg, reg_m=0.2, method="sinkhorn_stabilized")`,
  reg = 1 (default, Llama-3-8B configs) or 0.1 (Llama-3.2-3B configs);
- weights = plan row/column sums / (plan total / min(n, m)).

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run python pilot_sentence_audit/p4_exact_otpo.py
"""

from __future__ import annotations

import json
import random
import sys
import warnings
from pathlib import Path

import mlx.core as mx
import numpy as np
import ot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pilot2 as base  # noqa: E402

warnings.filterwarnings("ignore")
REGS = (1.0, 0.1)
REG_M = 0.2
MAX_SENTENCES = 300


def shifted_states(enc: base.Encoder, sentence: str):
    """Response-token ids and, for each, the state at the previous position (OTPO's alignment)."""
    ids = enc.hf.encode(enc.prefix + sentence, add_special_tokens=False)
    p = len(enc.prefix_ids)
    if ids[:p] != enc.prefix_ids:
        return None
    h = np.array(enc.model.model(mx.array([ids]))[0].astype(mx.float32))
    return ids[p:], h[p - 1 : len(ids) - 1]


def otpo_rejected_weights(hc: np.ndarray, hr: np.ndarray, reg: float) -> np.ndarray:
    cost = ot.dist(hc, hr, metric="euclidean") + 1e-6
    if cost.max() > 1:
        cost = cost / cost.max()
    G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(hc)), np.ones(len(hr)), cost, reg, REG_M,
                                          method="sinkhorn_stabilized")
    return G.sum(axis=0) / (G.sum() / min(len(hc), len(hr)))


def run_model(name: str, repo: str, items) -> dict:
    enc = base.Encoder(repo)
    rng = random.Random(base.SEED)
    usable = []
    for it in items:
        a, f = enc.single(it["anchor"]), enc.single(it["antonym"])
        syn = [s for s in it["synonyms"] if enc.single(s) is not None]
        if a is not None and f is not None and a != f and syn:
            usable.append({**it, "syn": syn[0], "id_anchor": a})
    rng.shuffle(usable)
    out = {r: {"flip_critical": [], "para_critical": [], "flip_after": [], "para_after": []} for r in REGS}
    n = 0
    for it in usable[:MAX_SENTENCES]:
        o = shifted_states(enc, it["sentence"])
        fl = shifted_states(enc, base.swap(it["sentence"], it["span"], it["antonym"]))
        pa = shifted_states(enc, base.swap(it["sentence"], it["span"], it["syn"]))
        if not (o and fl and pa) or not (len(o[0]) == len(fl[0]) == len(pa[0])):
            continue
        try:
            k = o[0].index(it["id_anchor"])
        except ValueError:
            continue
        n += 1
        for reg in REGS:
            for tag, other in (("flip", fl), ("para", pa)):
                w = otpo_rejected_weights(o[1], other[1], reg)
                out[reg][f"{tag}_critical"].append(float(w[k]))
                if k + 1 < len(w):
                    out[reg][f"{tag}_after"].append(float(np.mean(w[k + 1:])))
    enc.close()
    summary = {"model": name, "n": n, "settings": {}}
    for reg, d in out.items():
        summary["settings"][f"reg={reg}, reg_m={REG_M}"] = {
            "median_weight_flip_word": float(np.median(d["flip_critical"])),
            "median_weight_synonym_word": float(np.median(d["para_critical"])),
            "median_weight_after_flip": float(np.median(d["flip_after"])),
            "median_weight_after_synonym": float(np.median(d["para_after"])),
            "share_flip_word_ge_1": float(np.mean(np.array(d["flip_critical"]) >= 0.999)),
        }
    return summary


def main() -> None:
    items = base.sentence_items()
    results = []
    for name, repo in base.MODELS:
        s = run_model(name, repo, items)
        print(name, s["n"], json.dumps(s["settings"], indent=1))
        results.append(s)
    payload = {"source": "github.com/Mimasss2/OTPO @ fb909ae, scripts/otpo_trainer.py", "models": results}
    (base.OUT_DIR / "p4_exact_otpo.json").write_text(json.dumps(payload, indent=1))
    dash = json.loads(base.DASH_PATH.read_text())
    dash["p4_exact"] = payload
    base.DASH_PATH.write_text(json.dumps(dash, indent=1))


if __name__ == "__main__":
    main()
