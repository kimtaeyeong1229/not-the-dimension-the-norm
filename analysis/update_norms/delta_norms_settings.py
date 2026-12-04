"""Relative update norms ||dW||/||W|| of the SVD frame across layers and search settings.

Same construction as src/vllm_worker_extn.py (fused qkv / o / gate_up / down, vLLM module order,
P = randn(u, r, r) seeded with seed + v_idx, dW = U S (sum_i v_i P_i) V^T), for the five capacity
configs in src/model_configs.py and the sigma grid of the runs. v is drawn as in the runs
(sigma * randn per group); we report the median over modules and draws.

Usage (inside vllm/vllm-openai:v0.8.5):
  python3 -I delta_norms_settings.py /data/model.safetensors /out/delta_norms_settings.json
"""
import json
import sys

import torch
from safetensors.torch import load_file

SEED, RANK, DRAWS = 42, 2, 200
CONFIGS = {"utiny": (1, 100), "tiny": (1, 10), "small": (2, 5), "medium": (4, 2), "large": (8, 1)}  # (u, ntie)
SIGMAS = (0.01, 0.05, 0.1, 0.5, 1.0)

weights = load_file(sys.argv[1])
n_layers = 1 + max(int(k.split(".")[2]) for k in weights if k.startswith("model.layers."))


def fused(i, kind):
    p = f"model.layers.{i}."
    if kind == "qkv":
        return torch.cat([weights[p + f"self_attn.{x}_proj.weight"] for x in "qkv"], 0)
    if kind == "o":
        return weights[p + "self_attn.o_proj.weight"]
    if kind == "gate_up":
        return torch.cat([weights[p + f"mlp.{x}_proj.weight"] for x in ("gate", "up")], 0)
    return weights[p + "mlp.down_proj.weight"]


mods = []
for kind in ("qkv", "o", "gate_up", "down"):
    for i in range(n_layers):
        W = fused(i, kind).float()
        mods.append(dict(kind=kind, layer=i, S=torch.linalg.svdvals(W)[:RANK], fro=float(torch.linalg.norm(W))))
print("svd done", flush=True)

gen = torch.Generator().manual_seed(0)
out = {}
for cfg, (u, _) in CONFIGS.items():
    P = [torch.randn(u, RANK, RANK, generator=torch.Generator().manual_seed(SEED + j)) for j in range(len(mods))]
    for sig in SIGMAS:
        rel = torch.empty(len(mods), DRAWS)
        for j, m in enumerate(mods):
            v = sig * torch.randn(DRAWS, u, generator=gen)
            R = torch.einsum("du,urs->drs", v, P[j])
            rel[j] = torch.linalg.norm(torch.diag(m["S"]) @ R, dim=(1, 2)) / m["fro"]
        med = rel.median(dim=1).values
        by_kind = {k: float(med[[j for j, m in enumerate(mods) if m["kind"] == k]].median()) for k in ("qkv", "o", "gate_up", "down")}
        third = n_layers // 3
        by_depth = {name: float(med[[j for j, m in enumerate(mods) if lo <= m["layer"] < hi]].median())
                    for name, lo, hi in (("early", 0, third), ("mid", third, 2 * third), ("late", 2 * third, n_layers))}
        out[f"{cfg}@{sig}"] = dict(median=float(med.median()), p05=float(med.quantile(0.05)), p95=float(med.quantile(0.95)),
                                   by_kind=by_kind, by_depth=by_depth)
    print(cfg, "done", flush=True)

json.dump(out, open(sys.argv[2], "w"), indent=1)
print(f"{'setting':14s} {'median':>8s} {'p05':>8s} {'p95':>8s}   by kind (qkv/o/gate_up/down)      by depth (early/mid/late)")
for k, r in out.items():
    bk = "/".join(f"{r['by_kind'][x]*100:.2f}" for x in ("qkv", "o", "gate_up", "down"))
    bd = "/".join(f"{r['by_depth'][x]*100:.2f}" for x in ("early", "mid", "late"))
    print(f"{k:14s} {r['median']*100:7.2f}% {r['p05']*100:7.2f}% {r['p95']*100:7.2f}%   {bk:32s}  {bd}")
