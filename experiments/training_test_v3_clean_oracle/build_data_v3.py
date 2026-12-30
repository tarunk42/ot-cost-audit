"""Data for training test v3: rejected = antonym flip + harmless rewording AFTER the flip only.

Design: README.md in this folder. Run locally (needs WordNet and the Qwen3.5 tokenizer); returns
token-level pairs with the positions of the flip and of the harmless swaps.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

from nltk.corpus import wordnet as wn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot_sentence_audit"))
import run_pilot2 as pilot  # noqa: E402

SPLIT_SEED = 20261214
MAX_HARMLESS = 3
STOP = set(("the a an and or but of to in on at for with by from is are was were be been it its this that these "
            "those he she they we you i his her their our your not as so").split())


def build(tok):
    hf = getattr(tok, "_tokenizer", tok)
    chat = [{"role": "user", "content": pilot.USER_PROMPT}]
    try:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    prefix_ids = hf.encode(prefix, add_special_tokens=False)
    P = len(prefix_ids)
    one = lambda w: len(hf.encode(" " + w, add_special_tokens=False)) == 1

    def encode(text):
        ids = hf.encode(prefix + text, add_special_tokens=False)
        return ids if ids[:P] == prefix_ids else None

    def harmless(word):
        for s in wn.synsets(word)[:1]:  # most common sense only
            for l in s.lemmas():
                n = l.name()
                if n.isalpha() and n.lower() != word.lower() and one(n) and not l.antonyms():
                    return n
        return None

    def apply(text, swaps):  # swaps: list of ((start, end), word); applied right to left
        for (a, b), w in sorted(swaps, key=lambda s: -s[0][0]):
            text = text[:a] + w + text[b:]
        return text

    diff = lambda x, y: [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
    items = []
    for it in pilot.sentence_items():
        if not (one(it["anchor"]) and one(it["antonym"])):
            continue
        s, span = it["sentence"], tuple(it["span"])
        extra = []
        for m in re.finditer(r"[A-Za-z]+", s):
            w = m.group()
            if m.start() <= span[1] or w.lower() in STOP or len(w) < 3 or not one(w):
                continue
            h = harmless(w)
            if h:
                extra.append((m.span(), h))
            if len(extra) == MAX_HARMLESS:
                break
        flip_sw = [(span, it["antonym"])]
        o, fl = encode(s), encode(apply(s, flip_sw))
        if not (o and fl) or len(o) != len(fl):
            continue
        fpos = diff(o, fl)
        if len(fpos) != 1:
            continue
        rw = rej = None
        hpos = []
        if extra:
            rw, rej = encode(apply(s, extra)), encode(apply(s, flip_sw + extra))
            hpos = diff(o, rw) if rw and len(rw) == len(o) else []
            ok = (rej and len(rej) == len(o) and len(hpos) == len(extra) and all(q > fpos[0] for q in hpos)
                  and sorted(diff(o, rej)) == sorted(fpos + hpos))
            if not ok:
                rw = rej = None
                hpos = []
        syn = next((x for x in it["synonyms"] if one(x)), None)
        sy = encode(apply(s, [(span, syn)])) if syn else None
        if sy is not None and (len(sy) != len(o) or len(diff(o, sy)) != 1):
            sy = None
        items.append({"anchor": it["anchor"], "sentence": s, "antonym": it["antonym"], "synonym": syn,
                      "harmless": [h for _, h in extra] if rej else [], "orig": o, "flip": fl, "reword": rw,
                      "rej": rej, "syn": sy, "flip_pos": fpos[0], "harmless_pos": hpos})
    anchors = sorted({e["anchor"] for e in items})
    random.Random(SPLIT_SEED).shuffle(anchors)
    test_anchors = set(anchors[: int(0.3 * len(anchors))])
    train = [e for e in items if e["anchor"] not in test_anchors and e["rej"] is not None]
    test = [e for e in items if e["anchor"] in test_anchors and e["syn"] is not None]
    return train, test, P


if __name__ == "__main__":
    from mlx_lm import load

    _, tok = load("mlx-community/Qwen3.5-0.8B-4bit")
    train, test, P = build(tok)
    print(f"train {len(train)}, test {len(test)}, prefix {P}")
    for e in train[:5]:
        print(" ", e["sentence"], "| flip:", e["anchor"], "->", e["antonym"], "| harmless:", e["harmless"])
