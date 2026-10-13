"""
Step 4: Residual-stream activation extraction per specialist.

For each specialist (180 from RandOpt top-K + 1 base = 181 points) we:
  1. apply v perturbation
  2. forward N math500 prompts (no generation needed)
  3. capture residual stream at LAYERS = [12, 15, 18, 21] post-block
     (matches Llama-Scope hook_point "blocks.L.hook_resid_post")
  4. mean-pool over real (non-pad) tokens of the user prompt
  5. restore weights

Output: ablation/sae-lens-validation/data/activations.npz with arrays
  acts_L12, acts_L15, acts_L18, acts_L21 : (181, 4096) bf16
  labels                                : (181,) str  -- config name
  seeds, sigmas, ranks, scores
  prompts_hash                          : sha256 of prompt set used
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
ROOT = os.path.dirname(os.path.dirname(CODE))
sys.path.insert(0, CODE)

from hf_tinylora  import HFTinyLoRA, TINYLORA_CONFIGS
from specialists  import load_top_k, Specialist
from data_prompts import get_math500_prompts


MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
LAYERS   = [12, 15, 18, 21]
OUT_DIR  = os.path.join(os.path.dirname(CODE), "data")


def _hash_prompts(items) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(it["prompt"].encode("utf-8"))
    return h.hexdigest()[:16]


class ActExtractor:
    """Hooks residual stream at each layer index L => model.model.layers[L]
    output (which is the post-MLP residual = hook_resid_post)."""

    def __init__(self, model, layers):
        self.layers = layers
        self.cache  = {L: None for L in layers}
        self.hooks  = []
        for L in layers:
            block = model.model.layers[L]
            def make_hook(layer_idx):
                def hook_fn(module, args, output):
                    # LlamaDecoderLayer output is a tuple where the first elem
                    # is the hidden state (residual after block).
                    if isinstance(output, tuple):
                        hs = output[0]
                    else:
                        hs = output
                    # save *reference*; we'll copy when we use it
                    self.cache[layer_idx] = hs.detach()
                return hook_fn
            self.hooks.append(block.register_forward_hook(make_hook(L)))

    def clear(self):
        self.cache = {L: None for L in self.layers}

    def remove(self):
        for h in self.hooks:
            h.remove()


def masked_mean(hs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """hs: (B,T,D)  mask: (B,T) bool/int.  Returns (B,D)."""
    m = mask.to(hs.dtype).unsqueeze(-1)
    s = (hs * m).sum(dim=1)
    n = m.sum(dim=1).clamp(min=1)
    return s / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--K_per_config", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--out", type=str,
                    default=os.path.join(OUT_DIR, "activations.npz"))
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[+] Loading {MODEL_ID} ...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda",
    )
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    # ---- prompts ----
    print(f"[+] Preparing {args.n_prompts} math500 prompts...")
    items = get_math500_prompts(n=args.n_prompts, model_id=MODEL_ID)
    p_hash = _hash_prompts(items)
    print(f"  prompts_hash={p_hash}")
    # Tokenize once.
    enc = tok([it["prompt"] for it in items], return_tensors="pt",
              padding=True, truncation=True, max_length=args.max_len).to("cuda")
    input_ids = enc.input_ids
    attn      = enc.attention_mask
    print(f"  tokenized: input_ids.shape={tuple(input_ids.shape)}, "
          f"max_len_in_batch={int(attn.sum(dim=1).max())}")

    # ---- specialists ----
    specs = load_top_k(K=args.K_per_config)
    print(f"[+] {len(specs)} specialists across configs")

    # base point: no perturbation
    specs_with_base = [None] + specs  # None == base

    # ---- TinyLoRA builders (share SVD cache across configs) ----
    print(f"[+] Building HFTinyLoRA for each config (shared SVD cache)...")
    svd_cache = {}
    builders = {}
    for cfg_name in ["ultra_tiny", "tiny", "small", "medium", "large"]:
        t0 = time.time()
        tl = HFTinyLoRA(model, cfg_name=cfg_name, seed=42).build(svd_cache=svd_cache)
        print(f"  {cfg_name}: v_dim={tl.tl_v_dim} groups={len(tl.tl_v_group_keys)} "
              f"build={time.time()-t0:.1f}s")
        builders[cfg_name] = tl

    # ---- FW: full-weight gaussian perturbation (memory-safe).
    # Match vLLM logic exactly (vllm_worker_extn.py:156-180):
    # both apply and restore regenerate noise from the same seed and add/sub
    # in-place, so we never need to store the full delta tensors.
    def fw_apply(seed: int, sigma: float):
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            gen = torch.Generator(device=p.device)
            gen.manual_seed(int(seed))
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            p.data.add_(noise, alpha=float(sigma))
            del noise
        torch.cuda.empty_cache()
        return (int(seed), float(sigma))     # token for restore

    def fw_restore(token):
        seed, sigma = token
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            gen = torch.Generator(device=p.device)
            gen.manual_seed(int(seed))
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            p.data.add_(noise, alpha=-float(sigma))
            del noise
        torch.cuda.empty_cache()

    # ---- Activation extractor (registered once) ----
    extractor = ActExtractor(model, LAYERS)

    # ---- Run ----
    N = len(specs_with_base)
    acts = {L: np.zeros((N, 4096), dtype=np.float32) for L in LAYERS}
    labels  = [None] * N
    seeds   = [0]    * N
    sigmas  = [0.0]  * N
    ranks   = [0]    * N
    scores  = [0.0]  * N
    is_base = [False]* N

    def collect_one_specialist(idx: int, s: Specialist | None):
        if s is None:
            labels[idx] = "base"
            is_base[idx] = True
            applied = None
            cleanup = lambda: None
        else:
            labels[idx] = s.config
            seeds[idx]  = s.seed
            sigmas[idx] = s.sigma
            ranks[idx]  = s.rank
            scores[idx] = s.score
            if s.config == "fw":
                applied = fw_apply(s.seed, s.sigma)
                cleanup = lambda: fw_restore(applied)
            else:
                builders[s.config].apply(seed=s.seed, sigma=s.sigma)
                cleanup = lambda: builders[s.config].restore()

        # forward in batches
        per_layer_sum = {L: torch.zeros(4096, device="cuda", dtype=torch.float32)
                         for L in LAYERS}
        cnt = 0
        try:
            B = args.batch_size
            for i in range(0, input_ids.shape[0], B):
                ids = input_ids[i:i+B]
                m   = attn[i:i+B]
                extractor.clear()
                with torch.no_grad():
                    _ = model(input_ids=ids, attention_mask=m, use_cache=False)
                # masked-mean over real tokens
                for L in LAYERS:
                    hs = extractor.cache[L]                 # (b,T,D) bf16
                    pooled = masked_mean(hs, m)             # (b,D)
                    per_layer_sum[L] += pooled.float().sum(dim=0)
                cnt += ids.shape[0]
            for L in LAYERS:
                acts[L][idx] = (per_layer_sum[L] / cnt).cpu().numpy()
        finally:
            cleanup()

    for idx, s in enumerate(specs_with_base):
        t0 = time.time()
        collect_one_specialist(idx, s)
        if (idx + 1) % 5 == 0 or idx < 3 or idx == N - 1:
            tag = "base" if s is None else f"{s.config:10s} r={s.rank:2d} sd={s.seed:11d} σ={s.sigma}"
            print(f"  [{idx+1:3d}/{N}]  {tag}   {time.time()-t0:.2f}s/spec")

    extractor.remove()

    # save
    np.savez_compressed(
        args.out,
        acts_L12=acts[12], acts_L15=acts[15], acts_L18=acts[18], acts_L21=acts[21],
        labels=np.array(labels),
        seeds =np.array(seeds,  dtype=np.int64),
        sigmas=np.array(sigmas, dtype=np.float32),
        ranks =np.array(ranks,  dtype=np.int32),
        scores=np.array(scores, dtype=np.float32),
        is_base=np.array(is_base),
        layers=np.array(LAYERS),
        prompts_hash=p_hash,
        n_prompts=args.n_prompts,
    )
    print(f"[+] Saved: {args.out}")


if __name__ == "__main__":
    main()
