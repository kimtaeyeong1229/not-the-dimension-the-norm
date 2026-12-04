"""Per-module update norms on the control cell (Qwen2.5-0.5B-Instruct, tiny config).

Reproduces the frames exactly as the experiment code builds them:
  - SVD frame  (src/vllm_worker_extn.py): P = randn(u, r, r, seed + v_idx), dW = U S (v P) V^T
  - R2 / R3    (ablation/norm_matched_control/norm_matched_worker_extn.py):
      M = randn(m, n, seed + 2 v_idx), P = randn(n, n, seed + 2 v_idx + 1), dW = alpha * v * (M P)  [R3: M only]
      alpha: per_module = ||U_r S_r V_r^T|| / ||MP||,  global = mean(ref) / mean(||MP||)
  - Full-weight RandOpt: dW = sigma_fw * N(0, 1) on every entry  ->  ||dW|| ~ sigma_fw sqrt(m n)
vLLM fuses q/k/v and gate/up, and iterates modules type by type (qkv, o, gate_up, down), which fixes v_idx.
Because dW is linear in the group scalar v, every ratio below holds for every candidate.

Usage (inside the project's `subspace` image):
  python -I delta_norms.py /data/model.safetensors /out/delta_norms.json
"""
import json
import sys

import torch
from safetensors.torch import load_file

SEED, RANK, U = 42, 2, 1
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


rows, v_idx = [], 0
for kind in ("qkv", "o", "gate_up", "down"):
    for i in range(n_layers):
        W = fused(i, kind).float()
        m, n = W.shape
        S = torch.linalg.svdvals(W)[:RANK]
        ref = float(torch.linalg.norm(S))  # ||U_r S_r V_r^T||_F
        P_svd = torch.randn(U, RANK, RANK, generator=torch.Generator().manual_seed(SEED + v_idx))[0]
        svd_lift = float(torch.linalg.norm(torch.diag(S) @ P_svd))  # ||U S P V^T|| = ||S P||
        M = torch.randn(m, n, generator=torch.Generator().manual_seed(SEED + 2 * v_idx))
        P = torch.randn(n, n, generator=torch.Generator().manual_seed(SEED + 2 * v_idx + 1))
        mp = float(torch.linalg.norm(M @ P))
        m_only = float(torch.linalg.norm(
            torch.randn(m, n, generator=torch.Generator().manual_seed(SEED + 2 * v_idx))))
        rows.append(dict(kind=kind, layer=i, m=m, n=n, fro=float(torch.linalg.norm(W)),
                         ref=ref, svd_lift=svd_lift, mp=mp, m_only=m_only))
        del M, P
        v_idx += 1
        print(f"{kind:8s} layer {i:2d} done", flush=True)

a_glob_mp = sum(r["ref"] for r in rows) / sum(r["mp"] for r in rows)
a_glob_m = sum(r["ref"] for r in rows) / sum(r["m_only"] for r in rows)
for r in rows:  # ||dW|| at |v| = 1 for each arm
    r["arm_svd"] = r["svd_lift"]
    r["arm_r2_per_module"] = r["ref"]
    r["arm_r2_global"] = a_glob_mp * r["mp"]
    r["arm_r3_global"] = a_glob_m * r["m_only"]
    r["arm_raw"] = r["mp"]


def stats(x):
    x = torch.tensor(x, dtype=torch.float64)
    q = torch.quantile(x, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64)).tolist()
    return dict(min=float(x.min()), p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], max=float(x.max()))


summary = {"modules": len(rows), "layers": n_layers}
for arm in ("arm_r2_per_module", "arm_r2_global", "arm_r3_global", "arm_raw"):
    summary[f"{arm} / svd_lift"] = stats([r[arm] / r["arm_svd"] for r in rows])
for sig in (0.01, 0.05, 0.1):
    summary[f"svd_lift ||dW||/||W|| at |v|={sig}"] = stats([sig * r["arm_svd"] / r["fro"] for r in rows])
for sfw in (0.0005, 0.001, 0.002):
    summary[f"full-weight ||dW||/||W|| at sigma_fw={sfw}"] = stats(
        [sfw * (r["m"] * r["n"]) ** 0.5 / r["fro"] for r in rows])
summary["alpha_global_mp"] = a_glob_mp
summary["alpha_global_m"] = a_glob_m
json.dump({"summary": summary, "rows": rows}, open(sys.argv[2], "w"), indent=1)
for k, v in summary.items():
    print(k, json.dumps(v) if isinstance(v, dict) else v)
