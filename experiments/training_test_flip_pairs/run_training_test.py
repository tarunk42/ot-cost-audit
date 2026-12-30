"""Training test: does OTPO-style token weighting change what a model learns on flip pairs?

Design and decision rule: README.md in this folder.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run python training_test_flip_pairs/run_training_test.py
Smoke test (few steps, one seed):
    HF_HUB_OFFLINE=1 SMOKE=1 uv run python training_test_flip_pairs/run_training_test.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import ot
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot_sentence_audit"))
import run_pilot2 as pilot  # noqa: E402

warnings.filterwarnings("ignore")

SMOKE = os.environ.get("SMOKE") == "1"
REPO = "mlx-community/gemma-3-270m-it-4bit"  # Qwen3.5 trains ~100 s/step on M1 (no differentiable fast kernel)
CONDITIONS = ("DPO", "OTPO", "Oracle")
SEEDS = (1, 2) if SMOKE else (1, 2, 3)
STEPS = 6 if SMOKE else 150
BATCH = 8
LR = 5e-5
BETA = 0.1
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
ORACLE_WEIGHT = 3.0
OTPO_REG, OTPO_REG_M = 1.0, 0.2
SPLIT_SEED = 20261214
LOG_EVERY = 2 if SMOKE else 10
LIVE_EVAL_EVERY = 3 if SMOKE else 25
LIVE_EVAL_N = 16 if SMOKE else 64

OUT_DIR = HERE / ("outputs_smoke" if SMOKE else "outputs")
DASH_PATH = HERE.parents[1] / "dashboard" / "data" / ("training_test_smoke.json" if SMOKE else "training_test.json")


# ---------------------------------------------------------------- data

def build_data(tok):
    hf = getattr(tok, "_tokenizer", tok)
    chat = [{"role": "user", "content": pilot.USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    prefix_ids = hf.encode(prefix, add_special_tokens=False)
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(hf.encode(" " + w, add_special_tokens=False))

    def encode(sentence):
        ids = hf.encode(prefix + sentence, add_special_tokens=False)
        return ids if ids[: len(prefix_ids)] == prefix_ids else None

    examples = []
    for it in pilot.sentence_items():
        a, f = single(it["anchor"]), single(it["antonym"])
        syn = [s for s in it["synonyms"] if single(s) is not None]
        if a is None or f is None or a == f or not syn:
            continue
        o = encode(it["sentence"])
        fl = encode(pilot.swap(it["sentence"], it["span"], it["antonym"]))
        sy = encode(pilot.swap(it["sentence"], it["span"], syn[0]))
        if not (o and fl and sy) or not (len(o) == len(fl) == len(sy)):
            continue
        resp = o[len(prefix_ids):]
        if a not in resp:
            continue
        examples.append({"anchor": it["anchor"], "sentence": it["sentence"], "antonym": it["antonym"],
                         "synonym": syn[0], "orig": o, "flip": fl, "syn": sy,
                         "k": len(prefix_ids) + resp.index(a)})
    anchors = sorted({e["anchor"] for e in examples})
    random.Random(SPLIT_SEED).shuffle(anchors)
    test_anchors = set(anchors[: int(0.3 * len(anchors))])
    train = [e for e in examples if e["anchor"] not in test_anchors]
    test = [e for e in examples if e["anchor"] in test_anchors]
    return train, test, len(prefix_ids)


# ---------------------------------------------------------------- model helpers

def pad(seqs):
    L = max(len(s) for s in seqs)
    ids = np.zeros((len(seqs), L), dtype=np.int32)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
    return mx.array(ids), [len(s) for s in seqs]


def token_logps(model, ids):
    """log p(token_j | <j) for j >= 1, shape [B, L-1]."""
    logits = model(ids).astype(mx.float32)
    lp = nn.log_softmax(logits[:, :-1], axis=-1)
    return mx.take_along_axis(lp, ids[:, 1:, None], axis=-1)[..., 0]


def response_mask(lengths, L, p):
    m = np.zeros((len(lengths), L - 1), dtype=np.float32)
    for i, n in enumerate(lengths):
        m[i, p - 1 : n - 1] = 1.0  # label positions p..n-1
    return mx.array(m)


def otpo_weights(model, chosen_ids, rejected_ids, lengths, p):
    """OTPO's released recipe on the current policy's last-layer states (detached)."""
    n = len(lengths)
    ids, _ = pad(chosen_ids + rejected_ids)
    h = mx.stop_gradient(model.model(ids).astype(mx.float32))
    h = np.array(h[:, :-1])  # state at t-1 for label t
    L1 = h.shape[1]
    wc, wr = np.zeros((n, L1), np.float32), np.zeros((n, L1), np.float32)
    for i in range(n):
        lo, hi = p - 1, lengths[i] - 1
        P, Q = h[i, lo:hi], h[n + i, lo:hi]
        cost = ot.dist(P, Q, metric="euclidean") + 1e-6
        if cost.max() > 1:
            cost = cost / cost.max()
        G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(P)), np.ones(len(Q)), cost, OTPO_REG, OTPO_REG_M,
                                              method="sinkhorn_stabilized")
        scale = G.sum() / min(len(P), len(Q))
        wc[i, lo:hi], wr[i, lo:hi] = G.sum(axis=1) / scale, G.sum(axis=0) / scale
    return mx.array(wc), mx.array(wr)


def margins(model, ref, batch, p, key):
    """Uniform-weight implicit reward margins (orig vs `key`) for evaluation."""
    out = []
    for i in range(0, len(batch), 16):
        chunk = batch[i : i + 16]
        ids, lens = pad([e["orig"] for e in chunk] + [e[key] for e in chunk])
        mask = response_mask(lens, ids.shape[1], p)
        lp = token_logps(model, ids) * mask
        n = len(chunk)
        pol = lp.sum(axis=1)
        refsum = mx.array([ref[e["sentence"], e["anchor"]]["orig"] for e in chunk] +
                          [ref[e["sentence"], e["anchor"]][key] for e in chunk])
        m = BETA * ((pol[:n] - refsum[:n]) - (pol[n:] - refsum[n:]))
        out.extend(np.array(m).tolist())
    return np.array(out)


def reference_sums(model, examples, p):
    ref = {}
    for i in range(0, len(examples), 16):
        chunk = examples[i : i + 16]
        for key in ("orig", "flip", "syn"):
            ids, lens = pad([e[key] for e in chunk])
            s = (token_logps(model, ids) * response_mask(lens, ids.shape[1], p)).sum(axis=1)
            for e, v in zip(chunk, np.array(s).tolist()):
                ref.setdefault((e["sentence"], e["anchor"]), {})[key] = v
    return ref


def reference_tokens(model, examples, p):
    """Per-token reference log-probs for weighted DPO, keyed like reference_sums."""
    ref = {}
    for i in range(0, len(examples), 16):
        chunk = examples[i : i + 16]
        for key in ("orig", "flip"):
            ids, lens = pad([e[key] for e in chunk])
            lp = np.array(token_logps(model, ids))
            for j, e in enumerate(chunk):
                ref.setdefault((e["sentence"], e["anchor"]), {})[key] = lp[j, : lens[j] - 1]
    return ref


# ---------------------------------------------------------------- one run

def run(condition, seed, train, test, p, live):
    mx.random.seed(seed)
    model, _ = load(REPO)
    model.freeze()
    ref_sum = reference_sums(model, test, p)
    ref_tok = reference_tokens(model, train, p)
    linear_to_lora_layers(model, len(model.layers), LORA)
    model.train()  # Qwen3.5 uses a differentiable (non-kernel) path only in training mode
    opt = optim.AdamW(learning_rate=LR)
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    live_test = test[:LIVE_EVAL_N]
    log = {"condition": condition, "seed": seed, "steps": [], "evals": []}
    live["runs"].append(log)

    def loss_fn(model, ids, mask, wc, wr, refc, refr, n):
        lp = token_logps(model, ids) * mask
        rc = (wc * (lp[:n] - refc)).sum(axis=1)
        rr = (wr * (lp[n:] - refr)).sum(axis=1)
        z = BETA * (rc - rr)
        return -mx.mean(nn.log_sigmoid(z)), z

    grad_fn = nn.value_and_grad(model, loss_fn)

    def evaluate(step, examples):
        model.eval()
        fm, sm = margins(model, ref_sum, examples, p, "flip"), margins(model, ref_sum, examples, p, "syn")
        model.train()
        return {"step": step, "flip_margin": float(fm.mean()), "syn_margin": float(sm.mean()),
                "discrimination": float((fm - sm).mean()), "flip_acc": float((fm > 0).mean())}, fm, sm

    log["evals"].append(evaluate(0, live_test)[0])
    t0 = time.time()
    for step in range(1, STEPS + 1):
        idx = [order[(step - 1) * BATCH % len(order) + j] for j in range(BATCH)]
        batch = [train[i % len(train)] for i in idx]
        n = len(batch)
        ids, lens = pad([e["orig"] for e in batch] + [e["flip"] for e in batch])
        mask = response_mask(lens, ids.shape[1], p)
        L1 = ids.shape[1] - 1
        refc = np.zeros((n, L1), np.float32)
        refr = np.zeros((n, L1), np.float32)
        for j, e in enumerate(batch):
            r = ref_tok[e["sentence"], e["anchor"]]
            refc[j, : len(r["orig"])], refr[j, : len(r["flip"])] = r["orig"], r["flip"]
        if condition == "DPO":
            wc = wr = mx.ones((n, L1))
        elif condition == "Oracle":
            w = np.ones((n, L1), np.float32)
            for j, e in enumerate(batch):
                w[j, e["k"] - 1] = ORACLE_WEIGHT  # label position of the swapped token
            wc = wr = mx.array(w)
        else:
            model.eval()
            wc, wr = otpo_weights(model, [e["orig"] for e in batch], [e["flip"] for e in batch], lens[:n], p)
            model.train()
        (loss, z), grads = grad_fn(model, ids, mask, wc, wr,
                                   mx.array(refc) * mask[:n], mx.array(refr) * mask[n:], n)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step % LOG_EVERY == 0 or step == 1:
            log["steps"].append({"step": step, "loss": float(loss), "train_acc": float(np.mean(np.array(z) > 0)),
                                 "sec": round(time.time() - t0, 1)})
            write_live(live)
        if step % LIVE_EVAL_EVERY == 0:
            log["evals"].append(evaluate(step, live_test)[0])
            write_live(live)

    final, fm, sm = evaluate(STEPS, test)
    log["final"] = final
    write_live(live)
    del model
    mx.clear_cache()
    return fm, sm


def write_live(live):
    live["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    DASH_PATH.write_text(json.dumps(live, indent=1))


# ---------------------------------------------------------------- main

def bootstrap_diff(a, b, rng, n=1000):
    d = a - b
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, tok = load(REPO)
    train, test, p = build_data(tok)
    print(f"pairs: train {len(train)}, test {len(test)}")
    live = {"meta": {"experiment": "training_test_flip_pairs", "model": REPO, "smoke": SMOKE,
                     "conditions": CONDITIONS, "seeds": SEEDS, "steps": STEPS, "batch": BATCH,
                     "train_pairs": len(train), "test_pairs": len(test),
                     "started": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            "runs": []}
    disc = {c: [] for c in CONDITIONS}
    for seed in SEEDS:
        for c in CONDITIONS:
            print(f"→ {c}, seed {seed}")
            fm, sm = run(c, seed, train, test, p, live)
            disc[c].append(fm - sm)
            print(f"   discrimination {np.mean(fm - sm):.4f}, flip acc {np.mean(fm > 0):.2%}")
    per_sentence = {c: np.mean(np.stack(v), axis=0) for c, v in disc.items()}
    rng = np.random.default_rng(SPLIT_SEED)
    oracle_vs_dpo = bootstrap_diff(per_sentence["Oracle"], per_sentence["DPO"], rng)
    otpo_vs_dpo = bootstrap_diff(per_sentence["OTPO"], per_sentence["DPO"], rng)
    if oracle_vs_dpo[1] <= 0:
        verdict = "INSENSITIVE"
    elif otpo_vs_dpo[2] < 0:
        verdict = "TRAP REACHES LEARNING"
    elif otpo_vs_dpo[1] > 0:
        verdict = "OTPO HELPS"
    else:
        verdict = "NO EFFECT DETECTED"
    live["decision"] = {"verdict": verdict, "oracle_minus_dpo": oracle_vs_dpo, "otpo_minus_dpo": otpo_vs_dpo,
                        "discrimination_mean": {c: float(v.mean()) for c, v in per_sentence.items()}}
    write_live(live)
    (OUT_DIR / "summary.json").write_text(json.dumps(live, indent=1))
    print("Decision:", json.dumps(live["decision"], indent=1))


if __name__ == "__main__":
    main()
