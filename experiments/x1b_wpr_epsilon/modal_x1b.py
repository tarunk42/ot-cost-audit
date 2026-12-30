"""X1b – does WPR's penalty still depend on word distances at its default ε? Design: README.md here.

WPR code: aailab-kaist/wpr @ da78884. `symmetrize_and_selfloop` (main_wpr.py) and
`sparse_sinkhorn_sequence_topk` (ppo_wpr_trainer.py) are copied verbatim below. The cost graph is the
same 512-nearest-neighbour L2 graph, but we only build the edges whose two endpoints are both inside the
per-context candidate set. WPR's Sinkhorn keeps only edges between support tokens, so this gives the same
sub-kernel.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run modal run x1b_wpr_epsilon/modal_x1b.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("ot-x1b-wpr-epsilon")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers==5.27.1", "numpy",
                                                                   "flash-linear-attention")
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)
K1, TOP_K, MAX_ITER, TOL = 512, 128, 10, 1e-6
EPSILONS = (0.01, 0.1, 1.0)
MASS = 0.1
SEED = 20261212
N_CONTEXTS = 200


# ----------------------------------------------------------------- WPR code (verbatim)

def symmetrize_and_selfloop(coo, self_val: float = 1.0):
    import torch
    """
    Given a sparse COO tensor of shape (L, L), add symmetric entries and self-loops.
    - For each (i,j,val), ensure (j,i,val) exists.
    - For each i, set (i,i) = self_val (override any existing).
    If duplicates occur, take the maximum value.
    """
    coo = coo.coalesce()
    idx = coo.indices()  # 2 x nnz
    vals = coo.values()  # nnz
    L = coo.size(0)

    # original entries
    i_idx, j_idx = idx[0], idx[1]
    v = vals

    # symmetric entries
    sym_i = torch.cat([i_idx, j_idx], dim=0)
    sym_j = torch.cat([j_idx, i_idx], dim=0)
    sym_v = torch.cat([v, v], dim=0)

    # self-loop entries
    self_idx = torch.arange(L, device=v.device)
    self_i = torch.cat([self_idx, ], dim=0)
    self_j = torch.cat([self_idx, ], dim=0)
    self_v = torch.full((L,), self_val, device=v.device)

    # combine all
    all_i = torch.cat([sym_i, self_i], dim=0)
    all_j = torch.cat([sym_j, self_j], dim=0)
    all_v = torch.cat([sym_v, self_v], dim=0)

    # unique (i,j) with max value
    coords = torch.stack([all_i, all_j], dim=1)  # (total, 2)
    unique_coords, inv = torch.unique(coords, dim=0, return_inverse=True)
    # reduce to max value per unique
    max_v = torch.zeros(unique_coords.size(0), device=v.device)
    max_v = max_v.scatter_reduce(0, inv, all_v, reduce='amax', include_self=True)

    new_idx = unique_coords.t()  # 2 x nnz_new
    return torch.sparse_coo_tensor(new_idx, max_v, (L, L), device=v.device)


def sparse_sinkhorn_sequence_topk(pi_r,  # (B,T,N)
                                  pi_theta,  # (B,T,N)
                                  K,  # (N,N)  sparse exp(-C/ε)
                                  start: int,
                                  ends,
                                  seq,  # (B,T)  label indices
                                  top_k: int = 128,
                                  epsilon: float = 0.01,
                                  max_iter: int = 10,
                                  tol: float = 1e-6,
                                  normalize=False):
    import torch
    B, T, N = pi_r.shape
    M = B * T
    device = pi_r.device

    pi_r_flat = pi_r.view(M, N)
    pi_theta_flat = pi_theta.view(M, N)

    active_list = [torch.arange(start, min(T, ends[b].item()), device=device) + b * T for b in range(B)]
    active_list = torch.cat(active_list, dim=0)
    active = torch.zeros(M, dtype=torch.bool, device=device)
    active[active_list] = True

    idx_r = torch.topk(pi_r_flat[active], top_k, dim=-1).indices  # (M,K)
    idx_t = torch.topk(pi_theta_flat[active], top_k, dim=-1).indices  # (M,K)
    idx_lab = seq[:, start:]

    support = torch.unique(torch.cat([idx_r.flatten(), idx_t.flatten(), idx_lab.flatten()], dim=-1))
    support, _ = torch.sort(support)  # (Ns,)
    support = torch.unique(torch.cat([support[support != 0], torch.tensor([1], device=support.device)]))
    Ns = support.numel()

    mapping = torch.full((N,), -1, dtype=torch.long, device=device)
    mapping[support] = torch.arange(Ns, device=device)  # support[i] -> i
    dust_idx = Ns

    pi_r_sub = pi_r_flat[:, support]  # (M,Ns)
    pi_t_sub = pi_theta_flat[:, support]

    tail_r = (1.0 - pi_r_sub.sum(-1, keepdim=True)).clamp_min(0.)  # (M,1)
    tail_t = (1.0 - pi_t_sub.sum(-1, keepdim=True)).clamp_min(0.)

    pi_r_sub = torch.cat([pi_r_sub, tail_r], dim=-1)  # (M,Ns+1)
    pi_t_sub = torch.cat([pi_t_sub, tail_t], dim=-1)

    Nsub = Ns + 1

    idx = K.indices()  # (2, nnz)
    val = K.values()

    keep = (mapping[idx[0]] >= 0) & (mapping[idx[1]] >= 0)
    row_new = mapping[idx[0, keep]]
    col_new = mapping[idx[1, keep]]
    val_new = val[keep]

    idx_dust = torch.tensor([[dust_idx], [dust_idx]], device=device)
    val_dust = torch.ones(1, device=device)

    K_sub = torch.sparse_coo_tensor(
        torch.cat([torch.stack([row_new, col_new]), idx_dust], dim=1),
        torch.cat([val_new, val_dust]),
        size=(Nsub, Nsub)
    ).coalesce()
    Kt_sub = K_sub.transpose(0, 1).coalesce()

    u = torch.ones(M, Nsub, device=device)
    v = torch.ones_like(u)

    active_list = [torch.arange(start, min(T, ends[b].item()), device=device) + b * T
                   for b in range(B)]
    active = torch.cat(active_list, dim=0)

    for _ in range(max_iter):
        if active.numel() == 0:
            break

        u_act = u[active]
        v_act = v[active]

        Kv = torch.sparse.mm(K_sub, v_act.t()).t()
        u_new = pi_t_sub[active] / (Kv + 1e-16)

        Ktu = torch.sparse.mm(Kt_sub, u_new.t()).t()
        v_new = pi_r_sub[active] / (Ktu + 1e-16)

        delta = (u_new - u_act).abs().max(dim=1).values
        u[active] = u_new
        v[active] = v_new

        active = active[delta > tol]

    seq_flat = seq.reshape(M)
    col_sub = mapping[seq_flat]  # (M,)
    col_sub = torch.where(col_sub < 0, col_sub.new_full((), dust_idx), col_sub)

    if normalize:
        u_max, _ = torch.max(u, dim=1, keepdim=True)
        u_scale = u / torch.where(u_max == 0, torch.ones_like(u_max), u_max)
        tiny = torch.finfo(torch.float32).tiny
        u_scale = torch.clamp(u_scale, min=tiny)
        f_sub = epsilon * torch.log(u_scale)
        f_sub = f_sub - f_sub.mean(dim=1, keepdim=True)
    else:
        f_sub = epsilon * torch.log(u + 1e-16)  # (M,Nsub)
    f_lab = f_sub[torch.arange(M, device=device), col_sub]  # (M,)
    f_labels = f_lab.view(B, T)

    return f_labels


# ----------------------------------------------------------------- experiment

@app.function(image=image, gpu="L4", timeout=3600, volumes={"/cache": hf_cache})
def run(contexts: list[list[int]]) -> dict:
    import os

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    os.environ["HF_HOME"] = "/cache"
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, cache_dir="/cache").to(dev).eval()
    E = model.get_input_embeddings().weight.detach().float()
    N = E.shape[0]

    def radius(ids):
        d = torch.cdist(E[ids], E)
        return torch.topk(d, K1 + 1, largest=False).values[:, K1]  # WPR drops the first hit (self)

    out = []
    for ci, ctx in enumerate(contexts):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ctx], device=dev)).logits[0, -1].float()
        pr = torch.softmax(logits, -1)
        src = int(pr.argmax())
        if pr[src] < MASS:
            out.append({"skipped": "source probability < 0.1"})
            continue
        cand = torch.topk(pr, TOP_K + 12).indices
        cand = torch.unique(torch.cat([cand, torch.tensor([1], device=dev)]))
        cand = cand[cand != 0]
        dC = torch.cdist(E[cand], E[cand])
        rC = radius(cand)
        adj = (dC <= rC[:, None]) | (dC <= rC[None, :])
        adj.fill_diagonal_(False)
        si = int((cand == src).nonzero()[0])
        top = [int(t) for t in torch.topk(pr, TOP_K).indices if int(t) not in (src, 0)]  # WPR drops token 0 from support
        pos = {int(t): i for i, t in enumerate(cand.tolist())}
        nb = [t for t in top if adj[si, pos[t]]]
        far = [t for t in top if not adj[si, pos[t]]]
        best = None
        for a in nb:
            for b in far:
                r = float(pr[a] / pr[b])
                if 1 / 1.1 <= r <= 1.1 and (best is None or abs(np.log(r)) < best[2]):
                    best = (a, b, abs(np.log(r)))
        targets = top  # all candidate targets (secondary measures); matched pair is a subset
        B = len(targets)
        pt = pr[None, :].repeat(B, 1).clone()
        tgt = torch.tensor(targets, device=dev)
        pt[torch.arange(B), src] -= MASS
        pt[torch.arange(B), tgt] += MASS
        lr = torch.log(pt[torch.arange(B), tgt] / pr[tgt]).cpu().numpy()
        dist = torch.linalg.norm(E[tgt] - E[src], dim=1).cpu().numpy()
        rec = {"source_prob": float(pr[src]), "n_neighbours_in_top": len(nb), "pair": None, "eps": {}}
        if best:
            rec["pair"] = {"near": best[0], "far": best[1], "p_near": float(pr[best[0]]), "p_far": float(pr[best[1]]),
                           "d_near": float(torch.linalg.norm(E[best[0]] - E[src])), "d_far": float(torch.linalg.norm(E[best[1]] - E[src]))}
        iu, ju = torch.nonzero(torch.triu(adj, 1), as_tuple=True)
        for eps in EPSILONS:
            vals = torch.exp(-dC[iu, ju] / eps)
            Kraw = torch.sparse_coo_tensor(torch.stack([cand[iu], cand[ju]]), vals, (N, N), device=dev)
            Kfull = symmetrize_and_selfloop(Kraw).coalesce()
            f = sparse_sinkhorn_sequence_topk(pr[None, None, :].repeat(B, 1, 1), pt[:, None, :], Kfull, 0,
                                              torch.ones(B, dtype=torch.long), tgt[:, None], top_k=TOP_K,
                                              epsilon=eps, max_iter=MAX_ITER, tol=TOL)[:, 0].cpu().numpy()
            e = {"corr_logratio": float(np.corrcoef(f, lr)[0, 1]), "corr_distance": float(np.corrcoef(f, dist)[0, 1])}
            if best:
                fn, ff = float(f[targets.index(best[0])]), float(f[targets.index(best[1])])
                e.update(f_near=fn, f_far=ff, discount=(ff - fn) / abs(ff) if ff != 0 else None)
            rec["eps"][str(eps)] = e
        out.append(rec)
        if ci % 25 == 0:
            print(f"context {ci}/{len(contexts)}")
    return {"records": out, "vocab": int(N)}


def build_contexts():
    import random
    import re
    import sys

    from mlx_lm import load

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "pilot_sentence_audit"))
    import run_pilot2 as pilot

    _, tok = load("mlx-community/Qwen3.5-0.8B-4bit")
    hf = getattr(tok, "_tokenizer", tok)
    prefix = tok.apply_chat_template([{"role": "user", "content": pilot.USER_PROMPT}], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
    items = pilot.sentence_items()
    random.Random(SEED).shuffle(items)
    ctxs, seen = [], set()
    for it in items:
        cut = it["sentence"][: it["span"][0]].rstrip()
        if len(cut.split()) < 2 or cut in seen:
            continue
        seen.add(cut)
        ctxs.append({"text": cut, "ids": hf.encode(prefix + cut, add_special_tokens=False)})
        if len(ctxs) == N_CONTEXTS:
            break
    return ctxs, hf


@app.local_entrypoint()
def main():
    import numpy as np

    here = Path(__file__).resolve().parent
    ctxs, hf = build_contexts()
    res = run.remote([c["ids"] for c in ctxs])
    recs = res["records"]
    rng = np.random.default_rng(SEED)

    def boot_median(x):
        x = np.array([v for v in x if v is not None and np.isfinite(v)])
        if len(x) == 0:
            return [None, None, None, 0]
        m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)]
        return [float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int(len(x))]

    paired = [r for r in recs if r.get("pair")]
    summary = {}
    for eps in map(str, EPSILONS):
        summary[eps] = {
            "discount_median": boot_median([r["eps"][eps].get("discount") for r in paired]),
            "corr_logratio_median": float(np.nanmedian([r["eps"][eps]["corr_logratio"] for r in recs if "eps" in r])),
            "corr_distance_median": float(np.nanmedian([r["eps"][eps]["corr_distance"] for r in recs if "eps" in r])),
        }
    d01 = summary["0.01"]["discount_median"]
    ctrl = [summary[e]["discount_median"] for e in ("0.1", "1.0")]
    ctrl_ok = any(c[0] is not None and c[0] > 0.2 and c[1] > 0 for c in ctrl)
    if d01[0] is not None and d01[0] > 0.2 and d01[1] > 0:
        verdict = "GEOMETRY ACTIVE AT DEFAULT"
    elif d01[0] is not None and -0.1 <= d01[0] <= 0.1 and -0.2 <= d01[1] and d01[2] <= 0.2 and ctrl_ok:
        verdict = "DEFAULT ε MUTES WPR's GEOMETRY"
    else:
        verdict = "INCONCLUSIVE"
    for r, c in zip(recs, ctxs):
        r["context"] = c["text"]
        if r.get("pair"):
            r["pair"]["near_tok"] = hf.decode([r["pair"]["near"]])
            r["pair"]["far_tok"] = hf.decode([r["pair"]["far"]])
    out = {"meta": {"experiment": "x1b_wpr_epsilon", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "wpr_code": "aailab-kaist/wpr @ da78884", "model": "Qwen/Qwen3.5-0.8B (bf16)", "k1": K1, "top_k": TOP_K,
                    "max_iter": MAX_ITER, "mass_moved": MASS, "contexts": len(recs),
                    "skipped": sum(1 for r in recs if r.get("skipped")), "matched_pairs": len(paired)},
           "summary": summary, "decision": {"verdict": verdict, "positive_control_ok": ctrl_ok}, "records": recs}
    (here / "outputs").mkdir(exist_ok=True)
    (here / "outputs" / "summary.json").write_text(json.dumps(out, indent=1))
    dash = here.parents[1] / "dashboard" / "data" / "x1_wpr.json"
    d = json.loads(dash.read_text())
    d["x1b"] = {k: out[k] for k in ("meta", "summary", "decision")}
    d["x1b"]["examples"] = [{"context": r["context"], **r["pair"], "f": {e: (r["eps"][e].get("f_near"), r["eps"][e].get("f_far")) for e in r["eps"]}}
                            for r in paired[:8]]
    dash.write_text(json.dumps(d, indent=1))
    print(json.dumps({"meta": out["meta"], "summary": summary, "decision": out["decision"]}, indent=1))
