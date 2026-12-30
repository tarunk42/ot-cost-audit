"""Training test v3 on Modal GPUs: rewording after the flip, spillover-free Oracle (see README.md here).

Design and decision rule: README.md in this folder. Data is built locally (WordNet + the Qwen3.5
tokenizer) and sent to 9 parallel GPU runs (3 conditions x 3 seeds). Progress is written to a
Modal Dict; the local entrypoint copies it to dashboard/data/training_test.json every few seconds.

Run from experiments/ (profile chosen per command, the active Modal profile is not changed):
    HF_HUB_OFFLINE=1 uv run modal run training_test_v3_clean_oracle/modal_train_v3.py
Smoke test:
    HF_HUB_OFFLINE=1 SMOKE=1 uv run modal run training_test_v3_clean_oracle/modal_train_v3.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

SMOKE = os.environ.get("SMOKE") == "1"
HF_REPO = "Qwen/Qwen3.5-0.8B"
CONDITIONS = ("DPO", "OTPO", "Oracle")
SEEDS = (1,) if SMOKE else (1, 2, 3, 4, 5)
CFG = {
    "steps": 6 if SMOKE else 150, "batch": 8, "lr": 5e-5, "beta": 0.1,
    "lora_rank": 8, "lora_alpha": 16, "otpo_reg": 1.0, "otpo_reg_m": 0.2,
    "log_every": 2 if SMOKE else 10, "live_eval_every": 3 if SMOKE else 25, "live_eval_n": 16 if SMOKE else 64,
}
SPLIT_SEED = 20261214

app = modal.App("ot-v3-training-test")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers==5.27.1", "peft", "accelerate", "pot", "numpy",
                 "flash-linear-attention")
)
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)
progress = modal.Dict.from_name("ot-v3-progress", create_if_missing=True)


@app.function(image=image, gpu="L4", timeout=3 * 3600, volumes={"/cache": hf_cache})
def train_run(condition: str, seed: int, train: list, test: list, p: int, cfg: dict, key: str) -> dict:
    import random

    import numpy as np
    import ot
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    os.environ["HF_HOME"] = "/cache"
    torch.manual_seed(seed)
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(HF_REPO, torch_dtype=torch.bfloat16, cache_dir="/cache").to(dev)
    hf_cache.commit()
    beta = cfg["beta"]

    def pad(seqs):
        L = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        return ids.to(dev), att.to(dev), [len(s) for s in seqs]

    def mask_for(lens, L):
        m = torch.zeros((len(lens), L - 1), device=dev)
        for i, n in enumerate(lens):
            m[i, p - 1 : n - 1] = 1.0
        return m

    def forward(ids, att, hidden=False):
        out = model(input_ids=ids, attention_mask=att, output_hidden_states=hidden, use_cache=False)
        lp = F.log_softmax(out.logits[:, :-1].float(), dim=-1)
        tok = lp.gather(-1, ids[:, 1:, None])[..., 0]
        return tok, (out.hidden_states[-1] if hidden else None)

    @torch.no_grad()
    def seq_sums(examples, key_):
        res = []
        for i in range(0, len(examples), 16):
            ch = examples[i : i + 16]
            ids, att, lens = pad([e[key_] for e in ch])
            tok, _ = forward(ids, att)
            res.extend((tok * mask_for(lens, ids.shape[1])).sum(1).tolist())
        return np.array(res)

    @torch.no_grad()
    def token_refs(examples, key_):
        res = []
        for i in range(0, len(examples), 16):
            ch = examples[i : i + 16]
            ids, att, lens = pad([e[key_] for e in ch])
            tok, _ = forward(ids, att)
            res.extend([tok[j, : lens[j] - 1].cpu() for j in range(len(ch))])
        return res

    # Reference = base model (computed before LoRA is attached).
    model.eval()
    rw_idx = np.array([i for i, e in enumerate(test) if e["reword"] is not None])
    ref_test = {k: seq_sums(test, k) for k in ("orig", "flip", "syn")}
    ref_rw = dict(zip(rw_idx.tolist(), seq_sums([test[i] for i in rw_idx], "reword")))
    ref_tr_c, ref_tr_r = token_refs(train, "orig"), token_refs(train, "rej")

    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=cfg["lr"])

    def otpo_weights(h, lens, n):
        h = h[:, :-1].detach().float().cpu().numpy()  # state at t-1 for label t (as in OTPO's code)
        L1 = h.shape[1]
        wc, wr = np.zeros((n, L1), np.float32), np.zeros((n, L1), np.float32)
        for i in range(n):
            lo, hi = p - 1, lens[i] - 1
            P, Q = h[i, lo:hi], h[n + i, lo:hi]
            cost = ot.dist(P, Q, metric="euclidean") + 1e-6
            if cost.max() > 1:
                cost = cost / cost.max()
            G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(P)), np.ones(len(Q)), cost, cfg["otpo_reg"],
                                                  cfg["otpo_reg_m"], method="sinkhorn_stabilized")
            sc = G.sum() / min(len(P), len(Q))
            wc[i, lo:hi], wr[i, lo:hi] = G.sum(1) / sc, G.sum(0) / sc
        return torch.tensor(wc, device=dev), torch.tensor(wr, device=dev)

    @torch.no_grad()
    def evaluate(step, examples, idx):
        model.eval()
        o = seq_sums(examples, "orig") - ref_test["orig"][idx]
        m = {k: beta * (o - (seq_sums(examples, k) - ref_test[k][idx])) for k in ("flip", "syn")}
        sub = [j for j, i in enumerate(idx) if int(i) in ref_rw]
        if sub:
            rws = seq_sums([examples[j] for j in sub], "reword") - np.array([ref_rw[int(idx[j])] for j in sub])
            m["reword"] = beta * (o[sub] - rws)
        else:
            m["reword"] = np.array([np.nan])
        model.train()
        fm, sm = m["flip"], m["syn"]
        return {"step": step, "flip_margin": float(fm.mean()), "syn_margin": float(sm.mean()),
                "reword_margin": (None if np.all(np.isnan(m["reword"])) else float(np.nanmean(m["reword"]))), "discrimination": float((fm - sm).mean()),
                "flip_acc": float((fm > 0).mean())}, fm, sm

    log = {"condition": condition, "seed": seed, "steps": [], "evals": [], "mech": [], "status": "running"}
    live_idx = np.arange(min(cfg["live_eval_n"], len(test)))
    live_set = [test[i] for i in live_idx]
    log["evals"].append(evaluate(0, live_set, live_idx)[0])
    progress[key] = log
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    model.train()
    t0 = time.time()
    B = cfg["batch"]
    for step in range(1, cfg["steps"] + 1):
        bidx = [order[((step - 1) * B + j) % len(order)] for j in range(B)]
        batch = [train[i] for i in bidx]
        ids, att, lens = pad([e["orig"] for e in batch] + [e["rej"] for e in batch])
        mask = mask_for(lens, ids.shape[1])
        L1 = ids.shape[1] - 1
        refc = torch.zeros((B, L1), device=dev)
        refr = torch.zeros((B, L1), device=dev)
        for j, i in enumerate(bidx):
            refc[j, : len(ref_tr_c[i])] = ref_tr_c[i].to(dev)
            refr[j, : len(ref_tr_r[i])] = ref_tr_r[i].to(dev)
        tok, h = forward(ids, att, hidden=(condition == "OTPO"))
        tok = tok * mask
        if condition == "DPO":
            wc = wr = torch.ones((B, L1), device=dev)
        elif condition == "Oracle":
            wc = torch.ones((B, L1), device=dev)
            for j, e in enumerate(batch):
                wc[j, e["flip_pos"]:] = 0.0  # keep labels up to and including the flip; drop everything after
            wr = wc
        else:
            wc, wr = otpo_weights(h, lens[:B], B)
            if step % cfg["log_every"] == 0 or step == 1:  # mechanism check
                f = [float(wr[j, e["flip_pos"] - 1]) for j, e in enumerate(batch)]
                hm = [float(wr[j, q - 1]) for j, e in enumerate(batch) for q in e["harmless_pos"]]
                other = [float(wr[j, q]) for j, e in enumerate(batch) for q in range(p - 1, lens[j] - 1)
                         if q + 1 != e["flip_pos"] and q + 1 not in e["harmless_pos"]]
                log["mech"].append({"step": step, "flip": float(np.mean(f)), "harmless": float(np.mean(hm)),
                                    "other": float(np.mean(other))})
        rc = (wc * (tok[:B] - refc * mask[:B])).sum(1)
        rr = (wr * (tok[B:] - refr * mask[B:])).sum(1)
        z = beta * (rc - rr)
        loss = -F.logsigmoid(z).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % cfg["log_every"] == 0 or step == 1:
            log["steps"].append({"step": step, "loss": float(loss.detach()), "train_acc": float((z.detach() > 0).float().mean()),
                                 "sec": round(time.time() - t0, 1)})
            progress[key] = log
        if step % cfg["live_eval_every"] == 0:
            log["evals"].append(evaluate(step, live_set, live_idx)[0])
            progress[key] = log
    final, fm, sm = evaluate(cfg["steps"], test, np.arange(len(test)))
    log.update(final=final, status="done")
    progress[key] = log
    return {"key": key, "flip_margins": fm.tolist(), "syn_margins": sm.tolist(), "log": log}


def build_data():
    import sys

    from mlx_lm import load

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_data_v3

    _, tok = load("mlx-community/Qwen3.5-0.8B-4bit")
    train, test, p = build_data_v3.build(tok)
    keep = ("anchor", "sentence", "antonym", "synonym", "harmless", "orig", "flip", "reword", "rej", "syn",
            "flip_pos", "harmless_pos")
    return [{k: e[k] for k in keep} for e in train], [{k: e[k] for k in keep} for e in test], p


@app.local_entrypoint()
def main():
    import numpy as np

    here = Path(__file__).resolve().parent
    dash = here.parents[1] / "dashboard" / "data" / ("training_test_v3_smoke.json" if SMOKE else "training_test_v3.json")
    out_dir = here / ("outputs_smoke" if SMOKE else "outputs")
    out_dir.mkdir(exist_ok=True)
    train, test, p = build_data()
    print(f"pairs: train {len(train)}, test {len(test)}; {len(CONDITIONS) * len(SEEDS)} runs on L4")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    keys = [f"{run_id}-{c}-{s}" for s in SEEDS for c in CONDITIONS]
    live = {"meta": {"experiment": "training_test_v3_clean_oracle", "model": HF_REPO, "backend": "Modal L4, PyTorch bf16",
                     "smoke": SMOKE, "conditions": CONDITIONS, "seeds": SEEDS, **CFG,
                     "train_pairs": len(train), "test_pairs": len(test),
                     "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}, "runs": []}
    calls = [train_run.spawn(k.split("-")[1], int(k.split("-")[2]), train, test, p, CFG, k) for k in keys]
    results = {}
    while len(results) < len(calls):
        for k, c in zip(keys, calls):
            if k in results:
                continue
            try:
                results[k] = c.get(timeout=0)
            except TimeoutError:
                pass
        live["runs"] = [progress.get(k) for k in keys if progress.get(k) is not None]
        live["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        dash.write_text(json.dumps(live, indent=1))
        time.sleep(8)

    disc = {c: [] for c in CONDITIONS}
    for k in keys:
        r = results[k]
        disc[k.split("-")[1]].append(np.array(r["flip_margins"]) - np.array(r["syn_margins"]))
    per_sentence = {c: np.mean(np.stack(v), axis=0) for c, v in disc.items()}
    rng = np.random.default_rng(SPLIT_SEED)

    def boot(a, b):
        d = a - b
        means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

    od = boot(per_sentence["Oracle"], per_sentence["DPO"])
    oo = boot(per_sentence["Oracle"], per_sentence["OTPO"])
    td = boot(per_sentence["OTPO"], per_sentence["DPO"])
    if od[1] <= 0:
        verdict = "INSENSITIVE"
    elif oo[1] <= 0:
        verdict = "OTPO MATCHES ORACLE"
    elif td[1] > 0:
        verdict = "PARTIAL"
    else:
        verdict = "TRAP REACHES LEARNING"
    live["decision"] = {"verdict": verdict, "oracle_minus_dpo": od, "oracle_minus_otpo": oo, "otpo_minus_dpo": td,
                        "discrimination_mean": {c: float(v.mean()) for c, v in per_sentence.items()}}
    live["runs"] = [results[k]["log"] for k in keys]
    live["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dash.write_text(json.dumps(live, indent=1))
    (out_dir / "summary.json").write_text(json.dumps({**live, "per_run": results}, indent=1))
    print("Decision:", json.dumps(live["decision"], indent=1))
