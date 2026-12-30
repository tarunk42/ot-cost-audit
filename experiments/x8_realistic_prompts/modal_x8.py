"""X8 – realistic question-and-answer items. Design and frozen rule: README.md here.

Stage 1 (`STAGE=nli`): the X3 NLI judge checks every candidate edit *with the question as context*
(premise "Question: q Answer: a", hypothesis the same with the edited answer). Paraphrase kept if
entailment >= 0.5 both ways; contradicting answer kept if contradiction >= 0.5 (X3 thresholds).
A planned hand check was dropped; see README.md.

Stage 2 (`STAGE=audit`): after the author's check, the X3 cost audit on the confirmed items, with the
question as the user prompt (entropic + exact OT, last layer, eps = 0.05 x median token distance,
random-word control).

Run from experiments/:
    HF_HUB_OFFLINE=1 STAGE=nli uv run modal run x8_realistic_prompts/modal_x8.py
    HF_HUB_OFFLINE=1 STAGE=audit uv run modal run x8_realistic_prompts/modal_x8.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
STAGE = os.environ.get("STAGE", "nli")
NLI_REPO = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
SEED = 20261215
MODELS = [
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B"),
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B"),
    ("Qwen2.5 7B Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("OLMo 2 1B Instruct", "allenai/OLMo-2-0425-1B-Instruct"),
    ("Phi-4 mini Instruct", "microsoft/Phi-4-mini-instruct"),
    ("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B"),
]

app = modal.App("ot-x8-realistic")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf", "tiktoken",
                      "pot", "numpy", "flash-linear-attention"))
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)


def swap(text, span, word):
    return text[: span[0]] + word + text[span[1]:]


def ctx(q, a):
    return f"Question: {q} Answer: {a}"


@app.function(image=image, gpu="L4", timeout=3600, volumes={"/cache": hf_cache})
def nli(pairs: list[list[str]]) -> list:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(NLI_REPO, cache_dir="/cache")
    model = AutoModelForSequenceClassification.from_pretrained(NLI_REPO, cache_dir="/cache").cuda().eval().half()
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), 128):
            ch = pairs[i: i + 128]
            enc = tok([p for p, _ in ch], [h for _, h in ch], return_tensors="pt", padding=True, truncation=True).to("cuda")
            pr = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            out.extend([[float(r[labels["entailment"]]), float(r[labels["contradiction"]])] for r in pr])
    return out


@app.function(image=image, gpu="L4", timeout=2 * 3600, volumes={"/cache": hf_cache})
def audit(name: str, repo: str, items: list[dict], pool: list[str]) -> dict:
    import random

    import numpy as np
    import ot
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir="/cache")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir="/cache").cuda().eval()
    base = model.get_decoder()
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    def prefix_for(q):
        chat = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def states(prefix, text):
        pids = tok.encode(prefix, add_special_tokens=False)
        ids = tok.encode(prefix + text, add_special_tokens=False)
        if ids[: len(pids)] != pids:
            return None
        return base(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0].float().cpu().numpy()[len(pids):]

    def cost(a, b, eps):
        M = ot.dist(a, b, metric="euclidean")
        wa, wb = np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b))
        return float(ot.sinkhorn2(wa, wb, M, eps, method="sinkhorn_stabilized", numItermax=2000)), float(ot.emd2(wa, wb, M))

    rng = random.Random(SEED)
    usable = []
    for it in items:
        a, f = single(it["anchor"]), single(it["antonym"])
        paras = [s for s in it["paraphrases"] if single(s) is not None and single(s) not in (a, f)]
        if a is None or f is None or a == f or not paras:
            continue
        usable.append({**it, "paras": paras})
    single_pool = [w for w in pool if single(w) is not None]
    resp = [states(prefix_for(it["question"]), it["answer"]) for it in usable[:60]]
    d = np.concatenate([ot.dist(r, r).ravel() for r in resp if r is not None])
    scale = float(np.median(d[d > 0]))
    eps = 0.05 * scale
    rows = []
    for it in usable:
        pre = prefix_for(it["question"])
        h0 = states(pre, it["answer"])
        rw = rng.choice([w for w in single_pool if w not in (it["anchor"], it["antonym"]) and w not in it["paras"]])
        fl = states(pre, swap(it["answer"], it["span"], it["antonym"]))
        rd = states(pre, swap(it["answer"], it["span"], rw))
        pc = []
        for s in it["paras"]:
            st = states(pre, swap(it["answer"], it["span"], s))
            if st is not None:
                pc.append((s, *cost(h0, st, eps)))
        if h0 is None or fl is None or rd is None or not pc:
            continue
        best = min(pc, key=lambda x: x[1])
        rec = {"id": it["id"], "domain": it["domain"], "anchor": it["anchor"], "antonym": it["antonym"],
               "best_synonym": best[0], "random_word": rw, "cost_para": best[1], "emd_para": min(x[2] for x in pc),
               "para_costs": {s: [c, e] for s, c, e in pc}}
        rec["cost_flip"], rec["emd_flip"] = cost(h0, fl, eps)
        rec["cost_rand"], rec["emd_rand"] = cost(h0, rd, eps)
        rows.append(rec)
    return {"model": name, "repo": repo, "scale": scale, "eps": eps, "n_usable": len(usable), "rows": rows}


def candidates():
    spec = importlib.util.spec_from_file_location("drafts", HERE / "items_draft.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = []
    for i, (dom, q, a, anchor, ant, syns) in enumerate(m.FINAL):
        mt = re.search(r"\b" + re.escape(anchor) + r"\b", a)
        out.append({"id": f"q{i:03d}", "domain": dom, "question": q, "answer": a, "anchor": anchor, "antonym": ant,
                    "synonyms": syns, "span": [mt.start(), mt.end()]})
    return out


@app.local_entrypoint()
def main():
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    if STAGE == "nli":
        items = candidates()
        pairs, index = [], []
        for i, it in enumerate(items):
            orig = ctx(it["question"], it["answer"])
            for s in it["synonyms"]:
                p = ctx(it["question"], swap(it["answer"], it["span"], s))
                pairs += [[orig, p], [p, orig]]
                index += [(i, "fwd", s), (i, "bwd", s)]
            pairs.append([orig, ctx(it["question"], swap(it["answer"], it["span"], it["antonym"]))])
            index.append((i, "flip", None))
        probs = nli.remote(pairs)
        fwd, bwd = {}, {}
        for (i, kind, s), (pe, pc) in zip(index, probs):
            if kind == "fwd":
                fwd[(i, s)] = pe
            elif kind == "bwd":
                bwd[(i, s)] = pe
            else:
                items[i]["flip_contra"] = pc
                items[i]["flip_valid"] = pc >= 0.5
        for i, it in enumerate(items):
            it["paraphrase_entail"] = {s: [fwd[(i, s)], bwd[(i, s)]] for s in it["synonyms"]}
            it["paraphrases"] = [s for s in it["synonyms"] if fwd[(i, s)] >= 0.5 and bwd[(i, s)] >= 0.5]
        (out / "candidates_nli.json").write_text(json.dumps(items, indent=1))
        kept = [it for it in items if it["flip_valid"] and it["paraphrases"]]
        print(f"candidates {len(items)}; contradiction valid {sum(it['flip_valid'] for it in items)}; "
              f"with valid paraphrase {sum(bool(it['paraphrases']) for it in items)}; both {len(kept)}")
    else:
        items = json.loads((out / "confirmed_items.json").read_text())
        pool = sorted({w for it in items for w in [it["anchor"], it["antonym"]] + it["synonyms"]})
        calls = {name: audit.spawn(name, repo, items, pool) for name, repo in MODELS}
        for name, c in calls.items():
            res = c.get()
            (out / f"{res['repo'].split('/')[-1]}_rows.json").write_text(json.dumps(res, indent=1))
            print(f"done {name}: n={len(res['rows'])}")
