"""X4 – Stage 2 leash comparison (design and frozen rule: README.md here).

For each NLI-validated item from X3 (context = sentence up to the anchor), take the frozen model's
next-token distribution πref and move half of the anchor's probability to the flip or to each validated
paraphrase. Penalties:
  KL(πθ‖πref) and reverse KL, both exact (only two entries change);
  embedding OT = exact W1 with the input-embedding Euclidean cost = moved mass × distance (a direct move
  is optimal under a metric cost, by the triangle inequality);
  WPR = its own dual penalty at the target (verbatim code), ε 0.01 and 0.1, for the Qwen3.5 models only.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run modal run x4_leash_comparison/modal_x4.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

SMOKE = os.environ.get("SMOKE") == "1"
MODELS = [
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B", True),
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B", True),
    ("Qwen2.5 7B Instruct", "Qwen/Qwen2.5-7B-Instruct", False),
    ("OLMo 2 1B Instruct", "allenai/OLMo-2-0425-1B-Instruct", False),
    ("Phi-4 mini Instruct", "microsoft/Phi-4-mini-instruct", False),
    ("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B", False),
]
if SMOKE:
    MODELS = [MODELS[0], MODELS[3]]
USER_PROMPT = "Write one sentence."
SEED = 20261214
BOOT = 1000
K1, TOP_K, MAX_ITER, TOL = 512, 128, 10, 1e-6
WPR_EPS = (0.01, 0.1)
HERE = Path(__file__).resolve().parent

app = modal.App("ot-x4-leash-comparison")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf", "tiktoken", "numpy",
                      "flash-linear-attention")
         .add_local_file(str(HERE / "wpr_verbatim.py"), "/root/wpr_verbatim.py"))
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="L4", timeout=4 * 3600, volumes={"/cache": hf_cache})
def audit(name: str, repo: str, do_wpr: bool, items: list[dict]) -> dict:
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    import wpr_verbatim as W

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir="/cache")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir="/cache").cuda().eval()
    E = model.get_input_embeddings().weight.detach().float()
    N = E.shape[0]
    chat = [{"role": "user", "content": USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    def radius(ids):
        d = torch.cdist(E[ids], E)
        return torch.topk(d, K1 + 1, largest=False).values[:, K1]

    rows = []
    for it in items:
        a, f = single(it["anchor"]), single(it["antonym"])
        paras = sorted({s for s in it["valid_paraphrases"] if single(s) is not None and single(s) not in (a, f)})
        if a is None or f is None or a == f or not paras:
            continue
        ctx = prefix + it["sentence"][: it["span"][0]].rstrip()
        ids = tok.encode(ctx, add_special_tokens=False)
        if tok.encode(ctx + " " + it["anchor"], add_special_tokens=False) != ids + [a]:
            continue  # the anchor must be the natural next token after this context
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1].float()
        pr = torch.softmax(logits.double(), -1)
        pa = float(pr[a]); m = pa / 2
        targets = [f] + [single(s) for s in paras]
        pt_ = [float(pr[t]) for t in targets]
        kl = [(pa - m) * np.log((pa - m) / pa) + (q + m) * np.log((q + m) / q) for q in pt_]
        rkl = [pa * np.log(pa / (pa - m)) + q * np.log(q / (q + m)) for q in pt_]
        ot_ = [m * float(torch.linalg.norm(E[a] - E[t])) for t in targets]
        rec = {"sentence": it["sentence"], "anchor": it["anchor"], "antonym": it["antonym"], "paraphrases": paras,
               "p_anchor": pa, "p_targets": pt_, "kl": kl, "rkl": rkl, "ot": ot_}
        if do_wpr:
            pr32 = pr.float()
            cand = torch.unique(torch.cat([torch.topk(pr32, TOP_K + 12).indices, torch.tensor(targets + [a, 1], device="cuda")]))
            cand = cand[cand != 0]
            dC = torch.cdist(E[cand], E[cand]); rC = radius(cand)
            adj = (dC <= rC[:, None]) | (dC <= rC[None, :]); adj.fill_diagonal_(False)
            iu, ju = torch.nonzero(torch.triu(adj, 1), as_tuple=True)
            B = len(targets)
            tg = torch.tensor(targets, device="cuda")
            pt = pr32[None, :].repeat(B, 1).clone()
            pt[torch.arange(B), a] -= m
            pt[torch.arange(B), tg] += m
            for eps in WPR_EPS:
                K = torch.sparse_coo_tensor(torch.stack([cand[iu], cand[ju]]), torch.exp(-dC[iu, ju] / eps), (N, N), device="cuda")
                K = W.symmetrize_and_selfloop(K).coalesce()
                fl = W.sparse_sinkhorn_sequence_topk(pr32[None, None, :].repeat(B, 1, 1), pt[:, None, :], K, 0,
                                                     torch.ones(B, dtype=torch.long), tg[:, None], top_k=TOP_K,
                                                     epsilon=eps, max_iter=MAX_ITER, tol=TOL)[:, 0].cpu().numpy()
                rec[f"wpr_{eps}"] = [float(x) for x in fl]
        rows.append(rec)
    return {"model": name, "repo": repo, "rows": rows}


def summarise(res):
    import numpy as np

    rng = np.random.default_rng(SEED)
    rows = res["rows"]

    def boot(v):
        v = np.asarray(v, float)
        if len(v) == 0:
            return [None, None, None]
        m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
        return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    leashes = ["kl", "rkl", "ot"] + [k for k in ("wpr_0.01", "wpr_0.1") if rows and k in rows[0]]
    aware = {L: np.array([r[L][0] > min(r[L][1:]) for r in rows], float) for L in leashes}
    neutral = {L: np.array([r[L][0] > r[L][1] for r in rows], float) for L in leashes}
    ratio = {L: float(np.median([r[L][0] / min(r[L][1:]) for r in rows if min(r[L][1:]) > 0])) for L in leashes}
    out = {"model": res["model"], "repo": res["repo"], "n": len(rows),
           "aware": {L: boot(v) for L, v in aware.items()},
           "aware_neutral": {L: boot(v) for L, v in neutral.items()},
           "median_ratio_flip_over_para": ratio,
           "ot_minus_kl": boot(aware["ot"] - aware["kl"]),
           "ot_minus_kl_neutral": boot(neutral["ot"] - neutral["kl"])}
    for L in ("wpr_0.01", "wpr_0.1"):
        if L in aware:
            out[f"{L}_minus_kl"] = boot(aware[L] - aware["kl"])
    return out


def decide(summ):
    above = [s["ot_minus_kl"][1] > 0 for s in summ]
    below = [s["ot_minus_kl"][2] < 0 for s in summ]
    need = 4 if len(summ) == 6 else max(1, round(len(summ) * 2 / 3))
    if sum(above) >= need:
        v = "OT LEASH MORE MEANING-AWARE"
    elif sum(not a for a in above) >= need:
        v = "OT LEASH NOT MORE MEANING-AWARE" + (" (KL MORE AWARE)" if sum(below) >= need else "")
    else:
        v = "MIXED"
    return {"verdict": v, "ot_above_kl": above, "ot_below_kl": below, "models_needed": need}


@app.local_entrypoint()
def main():
    out_dir = HERE / ("outputs_smoke" if SMOKE else "outputs")
    out_dir.mkdir(exist_ok=True)
    dash = HERE.parents[1] / "dashboard" / "data" / ("x4_smoke.json" if SMOKE else "x4.json")
    items = json.loads((HERE.parent / "x3_sentence_study" / "outputs" / "stimuli_validated.json").read_text())
    items = [it for it in items if it["flip_valid"] and it["valid_paraphrases"]]
    if SMOKE:
        items = items[:30]
    live = {"meta": {"experiment": "x4_leash_comparison", "smoke": SMOKE, "items": len(items),
                     "models": [m[0] for m in MODELS], "started": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            "models": []}
    dash.write_text(json.dumps(live, indent=1))
    calls = {n: audit.spawn(n, r, w, items) for n, r, w in MODELS}
    done = set()
    while len(done) < len(calls):
        for n, c in calls.items():
            if n in done:
                continue
            try:
                res = c.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:
                done.add(n); live.setdefault("errors", {})[n] = repr(e)[:500]; print("FAILED", n, repr(e)[:400])
                dash.write_text(json.dumps(live, indent=1)); continue
            done.add(n)
            (out_dir / f"{res['repo'].split('/')[-1]}_rows.json").write_text(json.dumps(res, indent=0))
            s = summarise(res)
            live["models"].append(s)
            print(f"done {n}: n={s['n']} aware KL={s['aware']['kl'][0]:.3f} OT={s['aware']['ot'][0]:.3f}")
            dash.write_text(json.dumps(live, indent=1))
        time.sleep(10)
    order = [m[0] for m in MODELS]
    live["models"].sort(key=lambda s: order.index(s["model"]))
    live["decision"] = decide(live["models"])
    live["meta"]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dash.write_text(json.dumps(live, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(live, indent=1))
    print("Decision:", json.dumps(live["decision"]))
