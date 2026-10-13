"""
sy/-style 5-D shared perturbation feature space for LLaMA-3.1-8B math500.

This is a *supplementary* representation -- the main comparison uses raw
residual activations on the LEFT panel (more directly comparable to
SAE features, both being post-forward neural state).  The 5-D space
here mirrors sy/common.py:build_shared so we can also do a sy/-style
t-SNE if helpful.

Features per specialist (length 5):
  [ rel_dW       , top2 , top64 , align , sigma ]
  - rel_dW : log-scale ||ΔW|| / ||W||
  - top2   : fraction of ||ΔW||^2 lying in the top-2 SVD subspace
             of the fused module weights (TL: 1.0 by construction;
             FW: r^2 / (m*n) ≈ 1e-6).
  - top64  : same but top-64 (TL: 1.0; FW: 64^2/(m*n) ≈ 6e-4 -> 6e-3).
  - align  : sqrt(top2) -- "alignment with adaptation subspace".
  - sigma  : noise scale used to sample the perturbation.

The within-config variation (different specialists from the same config
but different seeds) comes from the dependence of ||ΔW|| on ||v||,
which differs per-seed via v = sigma * eps[seed].
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from specialists  import load_top_k
from hf_tinylora  import TINYLORA_CONFIGS

MODEL_ID  = "meta-llama/Llama-3.1-8B-Instruct"
CACHE_DIR = os.path.join(os.path.dirname(CODE), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# Llama-3.1-8B fused-module shapes:
#   qkv     : (4096+1024+1024, 4096)
#   o       : (4096, 4096)
#   gate_up : (14336+14336, 4096)
#   down    : (4096, 14336)
LAYER_SHAPES = {"qkv": (6144, 4096), "o": (4096, 4096),
                "gate_up": (28672, 4096), "down": (4096, 14336)}
N_LAYERS = 32


def get_module_norms_and_svals(model=None):
    """Cache module-wise ||W||^2 and top-rank singular values.
    Returns (||W||_global, mod_norms[name]=||W_m||, svals[name]=S_topk)."""
    pth = os.path.join(CACHE_DIR, "module_stats.npz")
    if os.path.isfile(pth):
        d = np.load(pth, allow_pickle=True)
        return d["W_total_norm"].item(), dict(d["mod_norms"].item()), dict(d["svals"].item())
    assert model is not None, "need model to compute cache"
    norms = {}
    svals = {}
    W2_total = 0.0
    layers = model.model.layers
    print(f"[+] Computing module norms & top-64 singular values for {N_LAYERS} layers...")
    t0 = time.time()
    for li, layer in enumerate(layers):
        attn = layer.self_attn; mlp = layer.mlp
        with torch.no_grad():
            qkv = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], 0).float()
            o   = attn.o_proj.weight.float()
            gu  = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0).float()
            dn  = mlp.down_proj.weight.float()
            for name, W in [(f"L{li}.qkv", qkv), (f"L{li}.o", o),
                            (f"L{li}.gate_up", gu), (f"L{li}.down", dn)]:
                w2 = float((W ** 2).sum())
                norms[name] = float(w2 ** 0.5)
                W2_total += w2
                svals[name] = torch.linalg.svdvals(W)[:64].cpu().numpy()
            del qkv, o, gu, dn
        if (li+1) % 8 == 0:
            print(f"  {li+1}/32 layers  elapsed={time.time()-t0:.1f}s")
    W_total = float(W2_total ** 0.5)
    np.savez_compressed(pth,
        W_total_norm=np.array(W_total),
        mod_norms=np.array(norms, dtype=object),
        svals=np.array(svals, dtype=object))
    return W_total, norms, svals


def v_for_seed(cfg: str, seed: int, sigma: float):
    """Generate v exactly like vllm_worker_extn._generate_v_from_seed."""
    cfg_info = TINYLORA_CONFIGS[cfg]
    u, ntie = cfg_info["u"], cfg_info["ntie"]
    v_groups_per_type = (N_LAYERS + ntie - 1) // ntie
    v_dim = 4 * v_groups_per_type * u
    g = torch.Generator().manual_seed(int(seed))
    eps = torch.randn(v_dim, generator=g).numpy()
    return float(sigma) * eps, u, ntie, v_groups_per_type


def tl_features(cfg, seed, sigma, W_total, norms, svals):
    """Compute (rel_dW, top2, top64, align, sigma) for a TL specialist."""
    v, u, ntie, n_groups = v_for_seed(cfg, seed, sigma)
    rank = TINYLORA_CONFIGS[cfg]["rank"]   # = 2
    # sorted v-group key order: alphabetical
    types_sorted = ["down_proj", "o_proj", "q_proj", "up_proj"]
    sorted_keys = [f"{t}_g{g}" for t in types_sorted for g in range(n_groups)]
    key_to_idx = {k: i for i, k in enumerate(sorted_keys)}

    sum_dw2 = 0.0
    for li in range(N_LAYERS):
        g_idx = li // ntie
        # 4 module types, mapping fused-name -> v-group base type
        mods = [(f"L{li}.qkv",     "q_proj"),
                (f"L{li}.o",       "o_proj"),
                (f"L{li}.gate_up", "up_proj"),
                (f"L{li}.down",    "down_proj")]
        for mname, mtype in mods:
            v_key = f"{mtype}_g{g_idx}"
            slc = v[key_to_idx[v_key] * u : (key_to_idx[v_key] + 1) * u]
            v_sq = float((slc ** 2).sum())
            S_top = svals[mname][:rank]
            # E_P[||ΔW||^2] = (sum v_i^2) * (sum S_i^2)   (P ~ N(0,1) rank x rank)
            dw2 = v_sq * float((S_top ** 2).sum())
            sum_dw2 += dw2

    dw_norm = float(sum_dw2 ** 0.5)
    rel_dW  = dw_norm / W_total
    # By construction TL ΔW lives in the top-r=2 (≤64) SVD subspace.
    top2  = 1.0
    top64 = 1.0
    align = 1.0
    return rel_dW, top2, top64, align, float(sigma)


def fw_features(seed, sigma, W_total, norms, svals):
    """Compute (rel_dW, top2, top64, align, sigma) for an FW specialist.

    Full-weight Gaussian on every parameter:
      ||ΔW||^2 = sigma^2 * total_numel   (target params only).
    Top-r energy fraction per matrix: r^2 / (m*n).
    """
    total_numel = sum(m*n for (m,n) in LAYER_SHAPES.values()) * N_LAYERS
    dw_norm = float(sigma) * (total_numel ** 0.5)
    rel_dW  = dw_norm / W_total
    # average r^2/(m*n) across module shapes
    top2  = float(np.mean([(2  ** 2) / (m * n) for (m, n) in LAYER_SHAPES.values()]))
    top64 = float(np.mean([(64 ** 2) / (m * n) for (m, n) in LAYER_SHAPES.values()]))
    align = float(top2 ** 0.5)
    return rel_dW, top2, top64, align, float(sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K_per_config", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(CODE), "data", "sy_features.npz"))
    args = ap.parse_args()

    # Load cache or build
    if os.path.isfile(os.path.join(CACHE_DIR, "module_stats.npz")):
        print("[+] Using cached module_stats")
        W_total, norms, svals = get_module_norms_and_svals(model=None)
    else:
        from transformers import AutoModelForCausalLM
        print(f"[+] Loading {MODEL_ID} for SVD computation...")
        m = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        m.eval()
        W_total, norms, svals = get_module_norms_and_svals(model=m)
        del m; torch.cuda.empty_cache()
    print(f"  ||W||_total = {W_total:.1f}")

    specs = load_top_k(K=args.K_per_config)
    specs_with_base = [None] + specs
    rows = []
    labels = []; sigmas_l=[]; scores_l=[]; ranks_l=[]; seeds_l=[]; is_base=[]
    for s in specs_with_base:
        if s is None:
            rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
            labels.append("base"); sigmas_l.append(0.0); scores_l.append(0.0)
            ranks_l.append(0); seeds_l.append(0); is_base.append(True)
        else:
            labels.append(s.config); sigmas_l.append(s.sigma); scores_l.append(s.score)
            ranks_l.append(s.rank); seeds_l.append(s.seed); is_base.append(False)
            if s.config == "fw":
                rows.append(list(fw_features(s.seed, s.sigma, W_total, norms, svals)))
            else:
                rows.append(list(tl_features(s.config, s.seed, s.sigma, W_total, norms, svals)))
    X = np.asarray(rows, dtype=np.float64)
    print(f"[+] X.shape={X.shape}")
    print("  per-feature range:")
    feats = ["rel_dW","top2","top64","align","sigma"]
    for i, n in enumerate(feats):
        v = X[~np.array(is_base), i]
        print(f"  {n:8s}: min={v.min():.3e}  max={v.max():.3e}  mean={v.mean():.3e}")
    np.savez_compressed(args.out,
        X=X, labels=np.array(labels),
        sigmas=np.array(sigmas_l, dtype=np.float32),
        scores=np.array(scores_l, dtype=np.float32),
        ranks=np.array(ranks_l, dtype=np.int32),
        seeds=np.array(seeds_l, dtype=np.int64),
        is_base=np.array(is_base),
        feature_names=np.array(feats),
    )
    print(f"[+] Saved {args.out}")


if __name__ == "__main__":
    main()
