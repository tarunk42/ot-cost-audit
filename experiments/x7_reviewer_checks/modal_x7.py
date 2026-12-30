"""X7 – checks the reviewers asked for. Design and frozen rules: README.md here.

Parts A-C (per model, on the X3 validated items): simple distances vs transport, cosine ground cost,
OTPO position variants, PLOT's norm-gap cost. Every paraphrase's cost is saved, not only the cheapest.
Part D (per model): WPR neighbourhood (X1) and WPR epsilon test (X1b, WPR code verbatim) on six bf16 models.

Raw rows only; all summaries and frozen rules are computed locally by analyse_x7.py.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run modal run x7_reviewer_checks/modal_x7.py
Smoke test (2 models, few items):
    HF_HUB_OFFLINE=1 SMOKE=1 uv run modal run x7_reviewer_checks/modal_x7.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "x1b_wpr_epsilon"))

SMOKE = os.environ.get("SMOKE") == "1"
MODELS = [
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B"),
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B"),
    ("Qwen2.5 7B Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("OLMo 2 1B Instruct", "allenai/OLMo-2-0425-1B-Instruct"),
    ("Phi-4 mini Instruct", "microsoft/Phi-4-mini-instruct"),
    ("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B"),
]
if SMOKE:
    MODELS = [MODELS[0], MODELS[3]]
USER_PROMPT = "Write one sentence."
SEED = 20261214           # X3 seed (random words)
OTPO_REG, OTPO_REG_M = 1.0, 0.2
K1, TOP_K, TOL = 512, 128, 1e-6
EPS_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
MASS = 0.1
KS = (64, 128, 256, 512, 1024)

app = modal.App("ot-x7-reviewer-checks")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf", "tiktoken",
                      "pot", "numpy", "flash-linear-attention")
         .add_local_python_source("modal_x1b"))
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)


def swap(text, span, word):
    return text[: span[0]] + word + text[span[1]:]


def load(repo):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir="/cache")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir="/cache").cuda().eval()
    hf_cache.commit()
    chat = [{"role": "user", "content": USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return tok, model, prefix


# ----------------------------------------------------------------- Parts A-C

@app.function(image=image, gpu="L4", timeout=4 * 3600, volumes={"/cache": hf_cache})
def audit(name: str, repo: str, items: list[dict], pool: list[str]) -> dict:
    import random

    import numpy as np
    import ot
    import torch

    tok, model, prefix = load(repo)
    base = model.get_decoder()
    E_in = model.get_input_embeddings().weight.detach().float()
    E_out = model.get_output_embeddings().weight.detach().float()
    pids = tok.encode(prefix, add_special_tokens=False)
    P = len(pids)
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    @torch.no_grad()
    def states(text):
        ids = tok.encode(prefix + text, add_special_tokens=False)
        if ids[:P] != pids:
            return None
        h = base(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0].float().cpu().numpy()
        return h, ids

    unif = lambda n: np.full(n, 1 / n)

    def otpo_w(hc, hr):  # OTPO released recipe, rejected-side weights (as X3)
        c = ot.dist(hc, hr, metric="euclidean") + 1e-6
        if c.max() > 1:
            c = c / c.max()
        G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(hc)), np.ones(len(hr)), c, OTPO_REG, OTPO_REG_M,
                                              method="sinkhorn_stabilized")
        w = G.sum(0) / (G.sum() / min(len(hc), len(hr)))
        return w / w.mean()

    # X3's usable filter and scale (identical code path, so A7 must reproduce X3).
    rng = random.Random(SEED)
    usable = []
    for it in items:
        a, f = single(it["anchor"]), single(it["antonym"])
        paras = [s for s in it["valid_paraphrases"] if single(s) is not None and single(s) not in (a, f)]
        if a is None or f is None or a == f or not paras or not it["flip_valid"]:
            continue
        usable.append({**it, "paras": paras, "id_a": a})
    single_pool = [w for w in pool if single(w) is not None]
    sample = [states(it["sentence"]) for it in usable[:60]]
    resp = [s[0][P:] for s in sample if s is not None]
    d = np.concatenate([ot.dist(r, r).ravel() for r in resp])
    scale = float(np.median(d[d > 0]))
    eps = 0.05 * scale
    dc = np.concatenate([ot.dist(r, r, metric="cosine").ravel() for r in resp])
    scale_cos = float(np.median(dc[dc > 1e-9]))
    eps_cos = 0.05 * scale_cos

    rows = []
    for it in usable:
        o = states(it["sentence"])
        if o is None:
            continue
        h0, ids0 = o
        r0 = h0[P:]
        resp0 = ids0[P:]
        if it["id_a"] not in resp0:
            continue
        crit = resp0.index(it["id_a"])
        edits = [("paraphrase", s) for s in it["paras"]] + [("antonym", it["antonym"])]
        st = {w: states(swap(it["sentence"], it["span"], w)) for _, w in edits}
        if st[it["antonym"]] is None or not any(st[w] is not None for k, w in edits if k == "paraphrase"):
            continue
        rw = rng.choice([w for w in single_pool if w not in (it["anchor"], it["antonym"]) and w not in it["paras"]])
        st[rw] = states(swap(it["sentence"], it["span"], rw))
        if st[rw] is None:
            continue
        edits.append(("random", rw))
        ea = E_in[it["id_a"]]
        oa = E_out[it["id_a"]]
        recs = []
        for kind, w in edits:
            if st[w] is None:
                continue
            h1, ids1 = st[w]
            r1 = h1[P:]
            same = len(ids1) == len(ids0)
            M = ot.dist(r0, r1, metric="euclidean")
            Mc = ot.dist(r0, r1, metric="cosine")
            wa, wb = unif(len(r0)), unif(len(r1))
            G = ot.emd(wa, wb, M)
            wid = single(w)
            e = {"kind": kind, "word": w, "same_len": same,
                 "sink": float(ot.sinkhorn2(wa, wb, M, eps, method="sinkhorn_stabilized", numItermax=2000)),
                 "emd": float((G * M).sum()),
                 "diag": float(np.trace(G)) if same else None,
                 "sink_cos": float(ot.sinkhorn2(wa, wb, Mc, eps_cos, method="sinkhorn_stabilized", numItermax=2000)),
                 "emd_cos": float(ot.emd2(wa, wb, Mc)),
                 "pooled_cos": float(1 - np.dot(r0.mean(0), r1.mean(0)) / (np.linalg.norm(r0.mean(0)) * np.linalg.norm(r1.mean(0))))}
            if wid is not None:
                ew, ow = E_in[wid], E_out[wid]
                e.update(emb_euc=float(torch.linalg.norm(ea - ew)),
                         emb_cos=float(1 - torch.nn.functional.cosine_similarity(ea, ew, dim=0)),
                         plot_in=float(abs(torch.linalg.norm(ea) - torch.linalg.norm(ew))),
                         plot_out=float(abs(torch.linalg.norm(oa) - torch.linalg.norm(ow))))
            if same:
                e["tok"] = float(np.linalg.norm(r0[crit] - r1[crit]))
                e["aligned"] = float(np.linalg.norm(r0 - r1, axis=1).mean())
            recs.append(e)
        paras = [e for e in recs if e["kind"] == "paraphrase"]
        best = min(paras, key=lambda e: e["sink"])
        flip = next(e for e in recs if e["kind"] == "antonym")
        row = {"sentence": it["sentence"], "anchor": it["anchor"], "antonym": it["antonym"], "crit": crit,
               "resp_len": len(resp0), "edits": recs, "best_synonym": best["word"]}
        # Part B: OTPO variants on the antonym and the cheapest paraphrase (by A7), equal lengths only.
        if flip["same_len"] and best["same_len"]:
            hf_, hp_ = st[it["antonym"]][0], st[best["word"]][0]
            n = len(ids0)
            prev = lambda h: h[P - 1 : n - 1]   # released: state at t-1 weights token t
            cur = lambda h: h[P:n]               # edited: state at t
            wf, wp = otpo_w(prev(h0), prev(hf_)), otpo_w(prev(h0), prev(hp_))
            cf, cp = otpo_w(cur(h0), cur(hf_)), otpo_w(cur(h0), cur(hp_))
            row["otpo"] = {"released_flip": float(wf[crit]), "released_para": float(wp[crit]),
                           "edited_flip": float(cf[crit]), "edited_para": float(cp[crit]),
                           "suffix_flip": float(wf[crit + 1:].mean()) if crit + 1 < len(wf) else None,
                           "suffix_para": float(wp[crit + 1:].mean()) if crit + 1 < len(wp) else None}
        rows.append(row)
    return {"model": name, "repo": repo, "scale": scale, "eps": eps, "scale_cos": scale_cos, "eps_cos": eps_cos,
            "n_usable": len(usable), "rows": rows}


# ----------------------------------------------------------------- Part D

@app.function(image=image, gpu="L4", timeout=3 * 3600, volumes={"/cache": hf_cache})
def wpr(name: str, repo: str, triples: list, contexts: list[str]) -> dict:
    import random

    import numpy as np
    import torch
    from modal_x1b import sparse_sinkhorn_sequence_topk, symmetrize_and_selfloop  # WPR code, verbatim

    tok, model, prefix = load(repo)
    dev = "cuda"
    E = model.get_input_embeddings().weight.detach().float()
    N = E.shape[0]
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    def knn_dists(ids, k=max(KS)):
        out = []
        for s in range(0, len(ids), 256):
            dd = torch.cdist(E[ids[s:s + 256]], E)
            out.append(torch.topk(dd, k + 1, largest=False).values)  # column 0 = self
        return torch.cat(out)

    # D1 – neighbourhood (X1 logic, bf16 HF tokenizer).
    kept = []
    for anchor, antonym, syns in triples:
        a, b = single(anchor), single(antonym)
        syn = [(s, single(s)) for s in syns]
        syn = [(s, t) for s, t in syn if t is not None and t not in (a, b)]
        if a is not None and b is not None and a != b and syn:
            kept.append((anchor, antonym, a, b, syn))
    rng = random.Random(20261212)
    pool = sorted({(w, t) for k in kept for w, t in [(k[0], k[2]), (k[1], k[3])]})
    rand = []
    for k in kept:
        while True:
            w, t = rng.choice(pool)
            if t not in (k[2], k[3]):
                rand.append((w, t)); break
    d1 = []
    if kept:
        A = E[[k[2] for k in kept]]
        best = []
        for i, k in enumerate(kept):
            ds = torch.linalg.norm(E[[t for _, t in k[4]]] - A[i], dim=1)
            j = int(ds.argmin()); best.append((k[4][j][0], k[4][j][1], float(ds[j])))
        ids_all = sorted({k[2] for k in kept} | {k[3] for k in kept} | {b[1] for b in best} | {t for _, t in rand})
        kd = knn_dists(ids_all)
        rad = {i: kd[n].cpu().numpy() for n, i in enumerate(ids_all)}   # rad[i][k] = k-th nearest other token
        for i, k in enumerate(kept):
            row = {"anchor": k[0], "antonym": k[1], "best_synonym": best[i][0], "random": rand[i][0],
                   "d_antonym": float(torch.linalg.norm(E[k[3]] - A[i])), "d_synonym": best[i][2],
                   "d_random": float(torch.linalg.norm(E[rand[i][1]] - A[i]))}
            da = torch.linalg.norm(E - A[i], dim=1)
            for lab, dist, tid in (("antonym", row["d_antonym"], k[3]), ("synonym", row["d_synonym"], best[i][1]),
                                   ("random", row["d_random"], rand[i][1])):
                row[f"rank_{lab}"] = int((da < dist).sum()) - 1   # excluding the anchor itself
                row[f"admit_{lab}"] = {str(kk): bool(dist <= rad[k[2]][kk] or dist <= rad[tid][kk]) for kk in KS}
            d1.append(row)

    # D2 – epsilon test (X1b logic; extra epsilons and a 50-iteration run at the default).
    pids = tok.encode(prefix, add_special_tokens=False)
    d2 = []
    for ci, ctx in enumerate(contexts):
        ids = tok.encode(prefix + ctx, add_special_tokens=False)
        if ids[:len(pids)] != pids:
            d2.append({"skipped": "prefix mismatch"}); continue
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float()
        pr = torch.softmax(logits, -1)
        if pr.shape[0] != N:   # pad/trim to embedding rows if the head differs
            pr = torch.nn.functional.pad(pr, (0, max(0, N - pr.shape[0])))[:N]
        src = int(pr.argmax())
        if pr[src] < MASS:
            d2.append({"skipped": "source probability < 0.1"}); continue
        cand = torch.topk(pr, TOP_K + 12).indices
        cand = torch.unique(torch.cat([cand, torch.tensor([1], device=dev)]))
        cand = cand[cand != 0]
        dC = torch.cdist(E[cand], E[cand])
        rC = torch.topk(torch.cdist(E[cand], E), K1 + 1, largest=False).values[:, K1]
        adj = (dC <= rC[:, None]) | (dC <= rC[None, :])
        adj.fill_diagonal_(False)
        si = int((cand == src).nonzero()[0])
        top = [int(t) for t in torch.topk(pr, TOP_K).indices if int(t) not in (src, 0)]
        pos = {int(t): i for i, t in enumerate(cand.tolist())}
        nb = [t for t in top if adj[si, pos[t]]]
        far = [t for t in top if not adj[si, pos[t]]]
        bestp = None
        for a in nb:
            for b in far:
                r = float(pr[a] / pr[b])
                if 1 / 1.1 <= r <= 1.1 and (bestp is None or abs(np.log(r)) < bestp[2]):
                    bestp = (a, b, abs(np.log(r)))
        rec = {"context": ctx, "source_prob": float(pr[src]), "n_neighbours_in_top": len(nb), "pair": None, "eps": {}}
        if not bestp:
            d2.append(rec); continue
        targets = top  # all candidate targets, as X1b (Sinkhorn support is pooled over rows)
        B = len(targets)
        ni, fi = targets.index(bestp[0]), targets.index(bestp[1])
        pt = pr[None, :].repeat(B, 1).clone()
        tgt = torch.tensor(targets, device=dev)
        pt[torch.arange(B), src] -= MASS
        pt[torch.arange(B), tgt] += MASS
        rec["pair"] = {"near": tok.decode([bestp[0]]), "far": tok.decode([bestp[1]]),
                       "d_near": float(torch.linalg.norm(E[bestp[0]] - E[src])),
                       "d_far": float(torch.linalg.norm(E[bestp[1]] - E[src]))}
        iu, ju = torch.nonzero(torch.triu(adj, 1), as_tuple=True)
        rec["median_link_distance"] = float(dC[iu, ju].median()) if len(iu) else None
        for eps, iters in [(e, 10) for e in EPS_GRID] + [(0.01, 50)]:
            vals = torch.exp(-dC[iu, ju] / eps)
            Kraw = torch.sparse_coo_tensor(torch.stack([cand[iu], cand[ju]]), vals, (N, N), device=dev)
            Kfull = symmetrize_and_selfloop(Kraw).coalesce()
            f = sparse_sinkhorn_sequence_topk(pr[None, None, :].repeat(B, 1, 1), pt[:, None, :], Kfull, 0,
                                              torch.ones(B, dtype=torch.long), tgt[:, None], top_k=TOP_K,
                                              epsilon=eps, max_iter=iters, tol=TOL)[:, 0].cpu().numpy()
            fn, ff = float(f[ni]), float(f[fi])
            rec["eps"][f"{eps}" if iters == 10 else f"{eps}_it{iters}"] = {
                "f_near": fn, "f_far": ff, "discount": (ff - fn) / abs(ff) if ff != 0 else None,
                "kernel_near": float(torch.exp(-torch.tensor(rec["pair"]["d_near"]) / eps))}
        d2.append(rec)
    return {"model": name, "repo": repo, "vocab": int(N), "d1": d1, "d2": d2}


# ----------------------------------------------------------------- local orchestration

def inputs():
    import random

    stim = json.loads((HERE.parent / "x3_sentence_study" / "outputs" / "stimuli_validated.json").read_text())
    keep = [it for it in stim if it["flip_valid"] and it["valid_paraphrases"]]
    pool = sorted({w for it in stim for w in [it["anchor"], it["antonym"]] + it["synonyms"]})
    sys.path.insert(0, str(HERE.parent / "pilot_trap_audit"))
    sys.path.insert(0, str(HERE.parent / "pilot_sentence_audit"))
    import run_pilot as p1
    import run_pilot2 as p2

    triples = [list(t) for t in p1.wordnet_triples()]
    items = p2.sentence_items()
    random.Random(20261212).shuffle(items)
    ctxs, seen = [], set()
    for it in items:
        cut = it["sentence"][: it["span"][0]].rstrip()
        if len(cut.split()) < 2 or cut in seen:
            continue
        seen.add(cut); ctxs.append(cut)
        if len(ctxs) == 200:
            break
    if SMOKE:
        keep, triples, ctxs = keep[:25], triples[::40], ctxs[:15]
    return keep, pool, triples, ctxs


@app.local_entrypoint()
def main():
    out = HERE / ("outputs_smoke" if SMOKE else "outputs")
    out.mkdir(exist_ok=True)
    keep, pool, triples, ctxs = inputs()
    print(f"items {len(keep)}, triples {len(triples)}, contexts {len(ctxs)}, models {len(MODELS)}")
    meta = {"experiment": "x7_reviewer_checks", "smoke": SMOKE,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": [m[0] for m in MODELS],
            "wpr_code": "aailab-kaist/wpr @ da78884 (verbatim functions via x1b)"}
    calls = {}
    for name, repo in MODELS:
        calls[("abc", name)] = audit.spawn(name, repo, keep, pool)
        calls[("d", name)] = wpr.spawn(name, repo, triples, ctxs)
    done = {}
    while len(done) < len(calls):
        for key, c in calls.items():
            if key in done:
                continue
            try:
                res = c.get(timeout=0)
                done[key] = True
                tag = "abc" if key[0] == "abc" else "wpr"
                (out / f"{res['repo'].split('/')[-1]}_{tag}.json").write_text(json.dumps(res))
                print(f"done {key}")
            except TimeoutError:
                pass
            except Exception as e:
                done[key] = False
                meta.setdefault("errors", {})[f"{key[0]}:{key[1]}"] = repr(e)[:500]
                print(f"FAILED {key}: {e!r}"[:600])
        time.sleep(10)
    meta["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("finished", json.dumps(meta.get("errors", {})))
