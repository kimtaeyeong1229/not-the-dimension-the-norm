"""
Combined Step 4+5: extract residual activations AND encode through SAE
in a single pass.

Memory-budget refactor: ONE LAYER AT A TIME. For each layer L we
(re)register a hook on the corresponding decoder block, load the matching
Llama-Scope SAE, iterate over all 181 specialists × N prompts, accumulate
the per-token JumpReLU(z) into a per-specialist mean signature, then drop
the SAE and free the hook before moving on to the next layer.

This avoids holding 4 SAEs + per-token features for 4 layers in GPU
memory simultaneously.

Per-specialist signature for layer L:
  h_L_spec = (1 / sum_p T_p) * sum_p sum_{t in real_tokens} JumpReLU(W_enc·n(x_{p,t})+b)
where p indexes prompts and t indexes real tokens.
"""
from __future__ import annotations
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import torch

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

from hf_tinylora  import HFTinyLoRA
from specialists  import load_top_k, Specialist
from data_prompts import get_math500_prompts
from sae          import LlamaScopeSAE


MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
OUT_DIR  = os.path.join(os.path.dirname(CODE), "data")


def _hash_prompts(items) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(it["prompt"].encode("utf-8"))
    return h.hexdigest()[:16]


def encode_one_layer(model, layer: int, sae: LlamaScopeSAE,
                     input_ids, attn, B: int,
                     specs_with_base, builders, fw_apply, fw_restore,
                     verbose_every: int = 10):
    """Run the full specialist loop for one layer and return (h_sigs, raw_acts).
    Hook is registered/unregistered inside this function."""
    N = len(specs_with_base)
    h_sig = np.zeros((N, sae.d_sae), dtype=np.float32)
    raw   = np.zeros((N, sae.d_model), dtype=np.float32)

    # accumulators on GPU
    acc_h = torch.zeros(sae.d_sae,   device="cuda", dtype=torch.float32)
    acc_r = torch.zeros(sae.d_model, device="cuda", dtype=torch.float32)
    cnt   = [0]
    cur_mask = [None]

    def hook_fn(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output  # (B,T,d_model)
        m  = cur_mask[0]                                          # (B,T)
        with torch.no_grad():
            # Encode per-token; result is float32.
            r = sae.encode(hs.to(sae.W_enc.dtype))
            feats = r["z_relu"]                                   # (B,T,d_sae) bf16
            # Apply mask: zero out padded positions before sum.
            mw = m.to(feats.dtype).unsqueeze(-1)                  # (B,T,1)
            # Reduce in bf16 to save memory, then upcast for accumulation.
            feats_masked = feats * mw                             # (B,T,d_sae) bf16
            local_sum_h = feats_masked.sum(dim=(0,1)).float()     # (d_sae,)
            del feats_masked
            local_sum_r = (hs.float() * mw.float()).sum(dim=(0,1))
            local_n     = mw.sum().item()
            acc_h.add_(local_sum_h)
            acc_r.add_(local_sum_r)
            cnt[0] += local_n
            del local_sum_h, local_sum_r, feats, r, mw

    block = model.model.layers[layer]
    h = block.register_forward_hook(hook_fn)
    overall_t0 = time.time()
    try:
        for idx, s in enumerate(specs_with_base):
            # apply
            if s is None:
                applied = None
            elif s.config == "fw":
                fw_apply(s.seed, s.sigma); applied = ("fw", s.seed, s.sigma)
            else:
                builders[s.config].apply(seed=s.seed, sigma=s.sigma)
                applied = ("tl", s.config)
            # reset accumulators
            acc_h.zero_(); acc_r.zero_(); cnt[0] = 0
            try:
                for i in range(0, input_ids.shape[0], B):
                    ids = input_ids[i:i+B]; m = attn[i:i+B]
                    cur_mask[0] = m
                    with torch.no_grad():
                        _ = model(input_ids=ids, attention_mask=m, use_cache=False)
            finally:
                if applied is None:
                    pass
                elif applied[0] == "fw":
                    fw_restore(applied[1], applied[2])
                else:
                    builders[applied[1]].restore()
            # write back
            n = max(1, cnt[0])
            h_sig[idx] = (acc_h / n).cpu().numpy()
            raw[idx]   = (acc_r / n).cpu().numpy()

            if (idx+1) % verbose_every == 0 or idx in (0, 1, N-1):
                tag = "base" if s is None else f"{s.config:10s} r={s.rank:2d} sd={s.seed:11d} σ={s.sigma}"
                elapsed = time.time() - overall_t0
                eta = elapsed * (N - idx - 1) / max(1, idx+1)
                density = float((h_sig[idx] > 0).mean())
                print(f"    L{layer}  [{idx+1:3d}/{N}]  {tag}  "
                      f"density={density:.3f} elapsed={elapsed:6.1f}s eta={eta:6.1f}s")
    finally:
        h.remove()
    return h_sig, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--K_per_config", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 15, 18, 21])
    ap.add_argument("--out", type=str,
                    default=os.path.join(OUT_DIR, "sae_signatures.npz"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[+] Loading {MODEL_ID}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s  GPU mem={torch.cuda.memory_allocated()/1e9:.1f}GB")

    # prompts
    print(f"[+] {args.n_prompts} math500 prompts")
    items = get_math500_prompts(n=args.n_prompts, model_id=MODEL_ID)
    p_hash = _hash_prompts(items)
    print(f"  prompts_hash={p_hash}")
    enc = tok([it["prompt"] for it in items], return_tensors="pt",
              padding=True, truncation=True, max_length=args.max_len).to("cuda")
    input_ids, attn = enc.input_ids, enc.attention_mask
    print(f"  tokenized: {tuple(input_ids.shape)}, real_max={int(attn.sum(1).max())}")

    # specialists + builders
    specs = load_top_k(K=args.K_per_config)
    specs_with_base = [None] + specs
    N = len(specs_with_base)
    print(f"[+] {len(specs)} specialists + 1 base = {N}")

    print("[+] Building HFTinyLoRA per config (shared SVD)...")
    svd_cache = {}
    builders = {}
    for cfg in ["ultra_tiny","tiny","small","medium","large"]:
        t0 = time.time()
        builders[cfg] = HFTinyLoRA(model, cfg_name=cfg, seed=42).build(svd_cache)
        print(f"  {cfg}: v_dim={builders[cfg].tl_v_dim} ({time.time()-t0:.1f}s)")
    print(f"  GPU mem after build: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    def fw_apply(seed, sigma):
        for _, p in model.named_parameters():
            if not p.is_floating_point(): continue
            g = torch.Generator(device=p.device); g.manual_seed(int(seed))
            n = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=g)
            p.data.add_(n, alpha=float(sigma)); del n
        torch.cuda.empty_cache()
    def fw_restore(seed, sigma):
        for _, p in model.named_parameters():
            if not p.is_floating_point(): continue
            g = torch.Generator(device=p.device); g.manual_seed(int(seed))
            n = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=g)
            p.data.add_(n, alpha=-float(sigma)); del n
        torch.cuda.empty_cache()

    # Per-layer storage
    all_h = {}
    all_r = {}
    labels  = [("base" if s is None else s.config) for s in specs_with_base]
    seeds   = np.array([0 if s is None else int(s.seed) for s in specs_with_base], dtype=np.int64)
    sigmas  = np.array([0.0 if s is None else float(s.sigma) for s in specs_with_base], dtype=np.float32)
    ranks   = np.array([0 if s is None else int(s.rank) for s in specs_with_base], dtype=np.int32)
    scores  = np.array([0.0 if s is None else float(s.score) for s in specs_with_base], dtype=np.float32)
    is_base = np.array([s is None for s in specs_with_base])

    for L in args.layers:
        print(f"\n[+] === Layer {L} ===")
        t0 = time.time()
        sae = LlamaScopeSAE(layer=L).to("cuda")
        print(f"  SAE loaded ({time.time()-t0:.1f}s, d_sae={sae.d_sae})  "
              f"GPU mem={torch.cuda.memory_allocated()/1e9:.1f}GB")
        h_sig, raw = encode_one_layer(
            model, L, sae, input_ids, attn, args.batch_size,
            specs_with_base, builders, fw_apply, fw_restore,
            verbose_every=20)
        all_h[L] = h_sig
        all_r[L] = raw
        del sae
        torch.cuda.empty_cache()
        d = (h_sig > 0).mean(); npos = (h_sig > 0).sum(1).mean()
        print(f"  L{L}: feature density={d:.4f}  mean_active_per_spec={npos:.1f}  "
              f"time={time.time()-t0:.1f}s")

    out = {
        "labels": np.array(labels), "seeds": seeds, "sigmas": sigmas,
        "ranks": ranks, "scores": scores, "is_base": is_base,
        "layers": np.array(args.layers), "prompts_hash": p_hash,
        "n_prompts": args.n_prompts,
    }
    for L in args.layers:
        out[f"h_L{L}"]   = all_h[L]
        out[f"raw_L{L}"] = all_r[L]
    np.savez_compressed(args.out, **out)
    print(f"\n[+] Saved {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
