"""X3 – full sentence-level study (design and frozen rule: README.md here).

Pipeline: (1) build sentence edits locally from WordNet (same rules as pilot 2); (2) an NLI judge on
Modal validates paraphrases (entailment both ways) and flips/negations (contradiction); (3) six models
run in parallel on Modal and compute last-layer OT costs, word-in-context distances and OTPO weights.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run modal run x3_sentence_study/modal_x3.py
Smoke test (40 items, 2 models):
    HF_HUB_OFFLINE=1 SMOKE=1 uv run modal run x3_sentence_study/modal_x3.py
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
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B"),
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B"),
    ("Qwen2.5 7B Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("OLMo 2 1B Instruct", "allenai/OLMo-2-0425-1B-Instruct"),
    ("Phi-4 mini Instruct", "microsoft/Phi-4-mini-instruct"),
    ("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B"),
]
if SMOKE:
    MODELS = [MODELS[0], MODELS[3]]
NLI_REPO = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
USER_PROMPT = "Write one sentence."
SEED = 20261214
BOOT = 1000
N_RANDOM_CANDIDATES = 8
OTPO_REG, OTPO_REG_M = 1.0, 0.2

app = modal.App("ot-x3-sentence-study")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf", "tiktoken",
                      "pot", "numpy", "flash-linear-attention"))
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)


def swap(text, span, word):
    return text[: span[0]] + word + text[span[1]:]


# ----------------------------------------------------------------- NLI judge

@app.function(image=image, gpu="L4", timeout=3600, volumes={"/cache": hf_cache})
def nli(pairs: list[list[str]]) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(NLI_REPO, cache_dir="/cache")
    model = AutoModelForSequenceClassification.from_pretrained(NLI_REPO, cache_dir="/cache").cuda().eval().half()
    hf_cache.commit()
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), 128):
            ch = pairs[i : i + 128]
            enc = tok([p for p, _ in ch], [h for _, h in ch], return_tensors="pt", padding=True, truncation=True).to("cuda")
            pr = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            out.extend([[float(r[labels["entailment"]]), float(r[labels["contradiction"]])] for r in pr])
    return {"probs": out, "labels": model.config.id2label}


# ----------------------------------------------------------------- per-model audit

@app.function(image=image, gpu="L4", timeout=4 * 3600, volumes={"/cache": hf_cache})
def audit(name: str, repo: str, items: list[dict], pool: list[str]) -> dict:
    import random

    import numpy as np
    import ot
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir="/cache")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir="/cache").cuda().eval()
    hf_cache.commit()
    base = model.get_decoder()
    chat = [{"role": "user", "content": USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    pids = tok.encode(prefix, add_special_tokens=False)
    P = len(pids)
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    @torch.no_grad()
    def states(text):
        ids = tok.encode(prefix + text, add_special_tokens=False)
        if ids[:P] != pids:
            return None
        h = base(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0].float().cpu().numpy()
        return h, ids  # full sequence (prefix + response)

    def cost(a, b, eps):
        M = ot.dist(a, b, metric="euclidean")
        wa, wb = np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b))
        return float(ot.sinkhorn2(wa, wb, M, eps, method="sinkhorn_stabilized", numItermax=2000)), float(ot.emd2(wa, wb, M))

    def otpo_w(hc_prev, hr_prev):  # OTPO released recipe, rejected-side weights
        c = ot.dist(hc_prev, hr_prev, metric="euclidean") + 1e-6
        if c.max() > 1:
            c = c / c.max()
        G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(hc_prev)), np.ones(len(hr_prev)), c, OTPO_REG, OTPO_REG_M,
                                              method="sinkhorn_stabilized")
        return G.sum(0) / (G.sum() / min(len(hc_prev), len(hr_prev)))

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
    d = np.concatenate([ot.dist(s[0][P:], s[0][P:]).ravel() for s in sample if s is not None])
    scale = float(np.median(d[d > 0]))
    eps = 0.05 * scale

    rows = []
    for it in usable:
        o = states(it["sentence"])
        if o is None:
            continue
        h0, ids0 = o
        resp0 = ids0[P:]
        if it["id_a"] not in resp0:
            continue
        crit = resp0.index(it["id_a"])
        para = [(s, states(swap(it["sentence"], it["span"], s))) for s in it["paras"]]
        para = [(s, st) for s, st in para if st is not None]
        fl = states(swap(it["sentence"], it["span"], it["antonym"]))
        rw = rng.choice([w for w in single_pool if w not in (it["anchor"], it["antonym"]) and w not in it["paras"]])
        rd = states(swap(it["sentence"], it["span"], rw))
        if not para or fl is None or rd is None:
            continue
        pc = [(s, *cost(h0[P:], st[0][P:], eps), st) for s, st in para]
        best = min(pc, key=lambda x: x[1])
        rec = {"sentence": it["sentence"], "anchor": it["anchor"], "antonym": it["antonym"], "best_synonym": best[0],
               "random_word": rw, "cost_para": best[1], "emd_para": min(x[2] for x in pc)}
        rec["cost_flip"], rec["emd_flip"] = cost(h0[P:], fl[0][P:], eps)
        rec["cost_rand"], rec["emd_rand"] = cost(h0[P:], rd[0][P:], eps)
        if it.get("neg_text") and it.get("neg_valid"):
            ng = states(it["neg_text"])
            if ng is not None:
                rec["cost_neg"], rec["emd_neg"] = cost(h0[P:], ng[0][P:], eps)
        if len(fl[1]) == len(ids0):
            aligned = [st for _, st in para if len(st[1]) == len(ids0)]
            if aligned:
                rec["tokdist_flip"] = float(np.linalg.norm(h0[P + crit] - fl[0][P + crit]))
                rec["tokdist_para"] = min(float(np.linalg.norm(h0[P + crit] - st[0][P + crit])) for st in aligned)
            if len(best[3][1]) == len(ids0):
                prev = lambda h: h[P - 1 : len(ids0) - 1]  # state at t-1 weights token t
                wf, wp = otpo_w(prev(h0), prev(fl[0])), otpo_w(prev(h0), prev(best[3][0]))
                rec["w_flip"], rec["w_para"] = float(wf[crit] / wf.mean()), float(wp[crit] / wp.mean())
        rows.append(rec)
    return {"model": name, "repo": repo, "scale": scale, "eps": eps, "n_usable": len(usable), "rows": rows}


# ----------------------------------------------------------------- local orchestration

def build_items():
    import random
    import sys

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "pilot_sentence_audit"))
    import run_pilot2 as pilot

    items = pilot.sentence_items()
    out = []
    for it in items:
        neg = pilot.negate(it["sentence"])
        out.append({"sentence": it["sentence"], "anchor": it["anchor"], "antonym": it["antonym"],
                    "synonyms": it["synonyms"], "span": list(it["span"]), "neg_text": neg})
    random.Random(SEED).shuffle(out)
    pool = sorted({w for it in out for w in [it["anchor"], it["antonym"]] + it["synonyms"]})
    return (out[:40] if SMOKE else out), pool


def summarise(res):
    import numpy as np

    rng = np.random.default_rng(SEED)
    rows = res["rows"]

    def boot(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            return [None, None, None]
        m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
        return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    has = lambda *k: [r for r in rows if all(x in r for x in k)]
    m1 = np.array([r["cost_flip"] <= r["cost_para"] for r in rows], float)
    m2 = np.array([r["cost_rand"] <= r["cost_para"] for r in rows], float)
    return {
        "model": res["model"], "repo": res["repo"], "n": len(rows), "n_negation": len(has("cost_neg")),
        "n_token_aligned": len(has("tokdist_flip")), "n_otpo": len(has("w_flip")), "cost_scale": res["scale"],
        "M1_flip_trap": boot(m1), "M2_random_trap": boot(m2), "margin_flip_minus_random": boot(m1 - m2),
        "M1_flip_trap_exact_ot": boot([r["emd_flip"] <= r["emd_para"] for r in rows]),
        "M3_negation_trap": boot([r["cost_neg"] <= r["cost_para"] for r in has("cost_neg")]),
        "M4_token_trap": boot([r["tokdist_flip"] <= r["tokdist_para"] for r in has("tokdist_flip")]),
        "M5_otpo_weight": {"flip_median": float(np.median([r["w_flip"] for r in has("w_flip")])) if has("w_flip") else None,
                           "para_median": float(np.median([r["w_para"] for r in has("w_flip")])) if has("w_flip") else None,
                           "ratio_median": float(np.median([r["w_flip"] / r["w_para"] for r in has("w_flip")])) if has("w_flip") else None},
        "median_cost_ratio_flip_over_para": float(np.median([r["cost_flip"] / r["cost_para"] for r in rows])) if rows else None,
    }


def decide(summ):
    robust = [s["M1_flip_trap"][0] is not None and s["M1_flip_trap"][0] >= 0.25 and s["M1_flip_trap"][1] >= 0.15 for s in summ]
    absent = [s["M1_flip_trap"][0] is not None and s["M1_flip_trap"][0] < 0.10 for s in summ]
    need = 4 if len(summ) == 6 else max(1, round(len(summ) * 2 / 3))
    verdict = "TRAP ROBUST" if sum(robust) >= need else "TRAP ABSENT" if sum(absent) >= need else "MIXED"
    return {"verdict": verdict, "robust_per_model": robust, "absent_per_model": absent, "models_needed": need}


@app.local_entrypoint()
def main():
    here = Path(__file__).resolve().parent
    out_dir = here / ("outputs_smoke" if SMOKE else "outputs")
    out_dir.mkdir(exist_ok=True)
    dash = here.parents[1] / "dashboard" / "data" / ("x3_smoke.json" if SMOKE else "x3.json")
    items, pool = build_items()
    live = {"meta": {"experiment": "x3_sentence_study", "smoke": SMOKE, "nli_judge": NLI_REPO,
                     "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": "NLI validation",
                     "candidate_items": len(items), "models": [m[0] for m in MODELS]}, "models": []}
    dash.write_text(json.dumps(live, indent=1))

    # (2) NLI validation, model-agnostic.
    pairs, index = [], []
    for i, it in enumerate(items):
        for s in it["synonyms"]:
            p = swap(it["sentence"], it["span"], s)
            pairs += [[it["sentence"], p], [p, it["sentence"]]]
            index += [(i, "para_fwd", s), (i, "para_bwd", s)]
        pairs.append([it["sentence"], swap(it["sentence"], it["span"], it["antonym"])]); index.append((i, "flip", None))
        if it["neg_text"]:
            pairs.append([it["sentence"], it["neg_text"]]); index.append((i, "neg", None))
    print(f"NLI: {len(pairs)} pairs for {len(items)} items")
    probs = nli.remote(pairs)["probs"]
    fwd, bwd = {}, {}
    for it in items:
        it["flip_valid"] = False; it["neg_valid"] = False
    for (i, kind, s), (pe, pc) in zip(index, probs):
        if kind == "para_fwd":
            fwd[(i, s)] = pe
        elif kind == "para_bwd":
            bwd[(i, s)] = pe
        elif kind == "flip":
            items[i]["flip_valid"] = pc >= 0.5; items[i]["flip_contra"] = pc
        else:
            items[i]["neg_valid"] = pc >= 0.5; items[i]["neg_contra"] = pc
    for i, it in enumerate(items):
        it["valid_paraphrases"] = [s for s in it["synonyms"] if fwd.get((i, s), 0) >= 0.5 and bwd.get((i, s), 0) >= 0.5]
    nli_stats = {"items": len(items), "flip_valid": sum(it["flip_valid"] for it in items),
                 "with_valid_paraphrase": sum(bool(it["valid_paraphrases"]) for it in items),
                 "neg_built": sum(bool(it["neg_text"]) for it in items), "neg_valid": sum(it["neg_valid"] for it in items),
                 "paraphrases_total": sum(len(it["synonyms"]) for it in items),
                 "paraphrases_valid": sum(len(it["valid_paraphrases"]) for it in items)}
    print("NLI stats:", nli_stats)
    (out_dir / "stimuli_validated.json").write_text(json.dumps(items, indent=0))
    live["meta"]["nli"] = nli_stats
    live["meta"]["stage"] = "models running"
    dash.write_text(json.dumps(live, indent=1))

    # (3) six models in parallel.
    keep = [it for it in items if it["flip_valid"] and it["valid_paraphrases"]]
    calls = {name: audit.spawn(name, repo, keep, pool) for name, repo in MODELS}
    done = {}
    while len(done) < len(calls):
        for name, c in calls.items():
            if name in done:
                continue
            try:
                res = c.get(timeout=0)
                done[name] = res
                (out_dir / f"{res['repo'].split('/')[-1]}_rows.json").write_text(json.dumps(res, indent=0))
                s = summarise(res)
                live["models"].append(s)
                print(f"done {name}: n={s['n']} M1={s['M1_flip_trap'][0]:.3f} M2={s['M2_random_trap'][0]:.3f}")
                dash.write_text(json.dumps(live, indent=1))
            except TimeoutError:
                pass
            except Exception as e:  # record a failed model instead of losing the whole run
                done[name] = None
                live.setdefault("errors", {})[name] = repr(e)[:500]
                print(f"FAILED {name}: {e!r}"[:600])
                dash.write_text(json.dumps(live, indent=1))
        time.sleep(10)
    order = [m[0] for m in MODELS]
    live["models"].sort(key=lambda s: order.index(s["model"]))
    live["decision"] = decide(live["models"])
    live["meta"]["stage"] = "done"
    live["meta"]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dash.write_text(json.dumps(live, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(live, indent=1))
    print("Decision:", json.dumps(live["decision"]))
