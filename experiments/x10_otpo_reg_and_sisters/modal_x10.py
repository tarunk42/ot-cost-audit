"""X10 – OTPO at ot_reg 0.1 and a WordNet sister-term control. Design and frozen rules: README.md here.

Run from experiments/:
    HF_HUB_OFFLINE=1 uv run modal run x10_otpo_reg_and_sisters/modal_x10.py
Smoke test: add SMOKE=1 (2 models, 30 items).
"""
from __future__ import annotations

import json
import os
import random
import zlib
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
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
SEED = 20261214
REG_M = 0.2
NLI_REPO = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

app = modal.App("ot-x10")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf", "tiktoken",
                      "pot", "numpy", "flash-linear-attention"))
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)


def swap(text, span, word):
    return text[: span[0]] + word + text[span[1]:]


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
            out.extend([float(r[labels["entailment"]]) for r in pr])
    return out


@app.function(image=image, gpu="L4", timeout=3 * 3600, volumes={"/cache": hf_cache})
def audit(name: str, repo: str, items: list[dict], pool: list[str]) -> dict:
    import numpy as np
    import ot
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache"
    tok = AutoTokenizer.from_pretrained(repo, cache_dir="/cache")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir="/cache").cuda().eval()
    chat = [{"role": "user", "content": USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    base = model.get_decoder()
    pids = tok.encode(prefix, add_special_tokens=False)
    P = len(pids)
    single = lambda w: (lambda ids: ids[0] if len(ids) == 1 else None)(tok.encode(" " + w, add_special_tokens=False))

    @torch.no_grad()
    def states(text):
        ids = tok.encode(prefix + text, add_special_tokens=False)
        if ids[:P] != pids:
            return None
        return base(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0].float().cpu().numpy(), ids

    def otpo_w(hc, hr, reg):
        c = ot.dist(hc, hr, metric="euclidean") + 1e-6
        if c.max() > 1:
            c = c / c.max()
        G = ot.unbalanced.sinkhorn_unbalanced(np.ones(len(hc)), np.ones(len(hr)), c, reg, REG_M,
                                              method="sinkhorn_stabilized", numItermax=5000)
        w = G.sum(0) / (G.sum() / min(len(hc), len(hr)))
        return w / w.mean()

    usable = []
    for it in items:
        a, f = single(it["anchor"]), single(it["antonym"])
        paras = [s for s in it["valid_paraphrases"] if single(s) is not None and single(s) not in (a, f)]
        if a is None or f is None or a == f or not paras or not it["flip_valid"]:
            continue
        usable.append({**it, "paras": paras, "id_a": a})
    sample = [states(it["sentence"]) for it in usable[:60]]
    resp = [s[0][P:] for s in sample if s is not None]
    d = np.concatenate([ot.dist(r, r).ravel() for r in resp])
    eps = 0.05 * float(np.median(d[d > 0]))
    unif = lambda n: np.full(n, 1 / n)
    cost = lambda r0, r1: float(ot.sinkhorn2(unif(len(r0)), unif(len(r1)), ot.dist(r0, r1), eps,
                                             method="sinkhorn_stabilized", numItermax=2000))
    pool1 = [w for w in pool if single(w) is not None]
    rng = random.Random(SEED)
    rows = []
    for it in usable:
        o = states(it["sentence"])
        if o is None or it["id_a"] not in o[1][P:]:
            continue
        h0, ids0 = o
        crit = ids0[P:].index(it["id_a"])
        st = {w: states(swap(it["sentence"], it["span"], w)) for w in it["paras"] + [it["antonym"]]}
        pc = {w: cost(h0[P:], st[w][0][P:]) for w in it["paras"] if st[w] is not None}
        if not pc or st[it["antonym"]] is None:
            continue
        best = min(pc, key=pc.get)
        row = {"anchor": it["anchor"], "sentence": it["sentence"], "cost_para": pc[best], "best": best,
               "cost_flip": cost(h0[P:], st[it["antonym"]][0][P:])}
        # Part 1: OTPO at reg 1.0 and 0.1 (equal lengths only, as X7)
        hf_, hp_ = st[it["antonym"]], st[best]
        if len(hf_[1]) == len(ids0) and len(hp_[1]) == len(ids0):
            n = len(ids0)
            prev = lambda h: h[P - 1: n - 1]
            cur = lambda h: h[P:n]
            for reg in (1.0, 0.1):
                for tag, f in (("released", prev), ("edited", cur)):
                    wf = otpo_w(f(h0), f(hf_[0]), reg)[crit]
                    wp = otpo_w(f(h0), f(hp_[0]), reg)[crit]
                    row[f"otpo_{tag}_{reg}"] = [float(wf), float(wp)]
        # Part 2: sister term
        sis = [s for s in it.get("sisters", []) if single(s) is not None]
        if sis:
            s = sis[0]
            ss = states(swap(it["sentence"], it["span"], s))
            rw = rng.choice([w for w in pool1 if w not in (it["anchor"], it["antonym"]) and w not in it["paras"]])
            sr = states(swap(it["sentence"], it["span"], rw))
            if ss is not None and sr is not None:
                row.update(sister=s, cost_sister=cost(h0[P:], ss[0][P:]), random=rw, cost_rand=cost(h0[P:], sr[0][P:]))
        rows.append(row)
    return {"model": name, "eps": eps, "rows": rows}


def sister_candidates(it):
    from nltk.corpus import wordnet as wn
    bad = {it["anchor"], it["antonym"], *it["synonyms"], *it["valid_paraphrases"]}
    for syn in wn.synsets(it["anchor"]):
        if syn.pos() not in ("n", "v"):
            continue
        for lem in syn.lemmas():
            if lem.name().lower() != it["anchor"] or it["antonym"] not in {a.name().lower() for a in lem.antonyms()}:
                continue
            ant_syns = {a.synset() for a in lem.antonyms()}
            bad |= {l.name().lower() for s in ant_syns | {syn} for l in s.lemmas()}
            out = []
            for h in syn.hypernyms():
                for sib in h.hyponyms():
                    if sib == syn or sib in ant_syns:
                        continue
                    out += [l.name() for l in sib.lemmas() if l.name().isalpha() and l.name().islower() and l.name() not in bad]
            out = sorted(set(out))
            random.Random(SEED + zlib.crc32(it["anchor"].encode())).shuffle(out)
            return out[:8]
    return []


@app.local_entrypoint()
def main():
    stim = json.loads((HERE.parent / "x3_sentence_study" / "outputs" / "stimuli_validated.json").read_text())
    keep = [it for it in stim if it["flip_valid"] and it["valid_paraphrases"]]
    pool = sorted({w for it in stim for w in [it["anchor"], it["antonym"]] + it["synonyms"]})
    if SMOKE:
        keep = keep[:30]
    cands = {i: sister_candidates(it) for i, it in enumerate(keep)}
    pairs, keys = [], []
    for i, cs in cands.items():
        for s in cs:
            t = swap(keep[i]["sentence"], keep[i]["span"], s)
            pairs += [[keep[i]["sentence"], t], [t, keep[i]["sentence"]]]
            keys.append((i, s))
    ent = nli.remote(pairs) if pairs else []
    for k, (i, s) in enumerate(keys):
        fwd, bwd = ent[2 * k], ent[2 * k + 1]
        if not (fwd >= 0.5 and bwd >= 0.5):  # not a paraphrase
            keep[i].setdefault("sisters", []).append(s)
    for i in cands:  # keep the seeded order
        keep[i]["sisters"] = [s for s in cands[i] if s in keep[i].get("sisters", [])]
    n_s = sum(bool(it.get("sisters")) for it in keep)
    print(f"items {len(keep)}; with noun/verb sister candidates {sum(bool(c) for c in cands.values())}; with valid sister {n_s}")
    out = HERE / ("outputs_smoke" if SMOKE else "outputs")
    out.mkdir(exist_ok=True)
    (out / "sisters.json").write_text(json.dumps({keep[i]["anchor"] + "|" + keep[i]["sentence"]: keep[i].get("sisters", []) for i in cands}, indent=0))
    for res in audit.starmap([(n, r, keep, pool) for n, r in MODELS], return_exceptions=True):
        if isinstance(res, Exception):
            print("FAILED", res); continue
        (out / f"{res['model'].replace(' ', '_')}.json").write_text(json.dumps(res))
        print("done", res["model"], len(res["rows"]), sum("sister" in r for r in res["rows"]))
