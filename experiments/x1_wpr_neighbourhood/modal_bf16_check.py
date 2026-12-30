"""X1 quantization check: repeat the Qwen3.5-0.8B analysis on the original bf16 input-embedding table.

Run from experiments/ after run_x1.py:
    HF_HUB_OFFLINE=1 uv run modal run x1_wpr_neighbourhood/modal_bf16_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("ot-x1-bf16-check")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers==5.27.1", "safetensors", "numpy")
hf_cache = modal.Volume.from_name("ot-hf-cache", create_if_missing=True)
K1 = 512


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/cache": hf_cache})
def rows_and_radii(ids: list[int]) -> dict:
    import os

    import torch
    from transformers import AutoModelForCausalLM

    os.environ["HF_HOME"] = "/cache"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", torch_dtype=torch.bfloat16, cache_dir="/cache")
    E = model.get_input_embeddings().weight.detach().float().cuda()
    q = E[torch.tensor(ids, device="cuda")]
    radii = []
    for s in range(0, len(ids), 256):
        d = torch.cdist(q[s : s + 256], E)
        radii.append(torch.topk(d, K1 + 1, largest=False).values[:, K1].cpu())
    return {"rows": q.cpu().numpy().tolist(), "radii": torch.cat(radii).numpy().tolist(), "vocab": int(E.shape[0])}


@app.local_entrypoint()
def main():
    import sys

    import numpy as np

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import run_x1 as x1

    data = json.loads((here / "outputs" / "qwen08_ids_for_bf16.json").read_text())
    kept = [(k[0], k[1], k[2], k[3], [tuple(s) for s in k[4]]) for k in data["kept"]]
    rand = [tuple(r) for r in data["rand"]]
    ids = sorted({k[2] for k in kept} | {k[3] for k in kept} | {t for k in kept for _, t in k[4]} | {t for _, t in rand})
    out = rows_and_radii.remote(ids)
    row = dict(zip(ids, np.array(out["rows"], dtype=np.float32)))
    rad = dict(zip(ids, np.array(out["radii"], dtype=np.float32)))
    res, _ = x1.analyse("Qwen3.5 0.8B (bf16, original weights)", lambda t: np.stack([row[i] for i in t]),
                        lambda t: np.array([rad[i] for i in t]), kept, rand)
    summ = json.loads((here / "outputs" / "summary.json").read_text())
    summ["bf16_check"] = res
    (here / "outputs" / "summary.json").write_text(json.dumps(summ, indent=1))
    x1.DASH.write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: res[k] for k in ("admit_antonym", "admit_best_synonym", "admit_random", "antonym_cheaper_when_both",
                                          "kernel_nonzero_f32", "kernel_ge_1e-16", "median_distance")}, indent=1))
