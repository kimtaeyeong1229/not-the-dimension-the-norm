"""
HF-transformers behavioural eval (fallback for when vLLM cannot hold the
TinyLoRA delta cache on a 32 GB GPU).

For each of 61 specialists (30 medium + 30 FW + 1 base) we apply the
perturbation, generate greedy max_new_tokens for n_problems math500 test
items (batched), score per-problem with the math500 reward fn, then
restore.

Output: data/behavioral.npz with (61, n_problems) int8 correctness matrix.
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
REPO = os.path.dirname(os.path.dirname(os.path.dirname(CODE)))
REPO = "/root/tinylora_with_neuralThicket"
sys.path.insert(0, REPO)
sys.path.insert(0, CODE)

from hf_tinylora import HFTinyLoRA, TINYLORA_CONFIGS
from specialists import load_top_k
from data_handlers.math500 import MATH500Handler

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MATH500_PATH = os.path.join(REPO, "data", "math-500", "test.jsonl")


@torch.no_grad()
def fw_apply(model, seed: int, sigma: float):
    """Apply full-weight Gaussian noise in place; restore = add -sigma*same."""
    for _, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        g = torch.Generator(device=p.device); g.manual_seed(int(seed))
        n = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=g)
        p.data.add_(n, alpha=float(sigma))
        del n
    torch.cuda.empty_cache()


@torch.no_grad()
def fw_restore(model, seed: int, sigma: float):
    for _, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        g = torch.Generator(device=p.device); g.manual_seed(int(seed))
        n = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=g)
        p.data.add_(n, alpha=-float(sigma))
        del n
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K_per_config", type=int, default=30)
    ap.add_argument("--n_problems", type=int, default=300)
    ap.add_argument("--start_idx", type=int, default=200,
                    help="skip first N rows (those are the RandOpt train split)")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(CODE), "data", "behavioral.npz"))
    args = ap.parse_args()

    handler = MATH500Handler()
    rows = handler.load_data(path=MATH500_PATH, split="test",
                             max_samples=args.n_problems,
                             start_index=args.start_idx)
    print(f"[+] loaded {len(rows)} math500 problems (start_idx={args.start_idx})")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[+] loading {MODEL_ID} (bf16, cuda)...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"      # required for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    # ---- tokenize all prompts up front ----
    prompt_strs = []
    for r in rows:
        prompt_strs.append(tok.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True))
    enc = tok(prompt_strs, return_tensors="pt",
              padding=True, truncation=True, max_length=512).to("cuda")
    input_ids = enc.input_ids; attn = enc.attention_mask
    print(f"  tokenized {input_ids.shape}, max real prompt len = {int(attn.sum(1).max())}")

    # ---- TinyLoRA wrapper for medium ----
    cfg = TINYLORA_CONFIGS["medium"]
    t0 = time.time()
    tl = HFTinyLoRA(model, cfg_name="medium", seed=42).build()
    print(f"[+] HF TinyLoRA built  v_dim={tl.tl_v_dim}  modules={len(tl.tl_modules)}  "
          f"build_t={time.time()-t0:.1f}s")

    # ---- specialists ----
    specs = load_top_k(K=args.K_per_config, configs=["medium"], include_fw=True)
    specs_with_base = [None] + specs
    N = len(specs_with_base)
    print(f"[+] {N} specialists  (base + {len(specs)})")

    correctness = np.zeros((N, len(rows)), dtype=np.int8)
    labels  = [None] * N
    seeds_a = [0]    * N
    sigmas_a= [0.0]  * N
    ranks_a = [0]    * N
    scores_a= [0.0]  * N
    is_base = [False] * N

    @torch.no_grad()
    def gen_for_current_model():
        outs = np.zeros(len(rows), dtype=np.int8)
        B = args.batch_size
        for i in range(0, input_ids.shape[0], B):
            ids = input_ids[i:i+B]; m = attn[i:i+B]
            out = model.generate(input_ids=ids, attention_mask=m,
                                 max_new_tokens=args.max_tokens,
                                 do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=tok.eos_token_id)
            for j in range(out.shape[0]):
                gen = out[j, ids.shape[1]:].tolist()
                txt = tok.decode(gen, skip_special_tokens=True)
                gt = rows[i + j]["ground_truth"]
                try:
                    r = float(handler.compute_reward(txt, gt))
                except Exception:
                    r = 0.0
                outs[i + j] = 1 if r > 0.5 else 0
        return outs

    overall_t0 = time.time()
    for idx, s in enumerate(specs_with_base):
        t0 = time.time()
        applied = None
        if s is None:
            labels[idx] = "base"; is_base[idx] = True
        else:
            labels[idx] = s.config
            seeds_a[idx]  = s.seed; sigmas_a[idx] = s.sigma
            ranks_a[idx]  = s.rank; scores_a[idx] = s.score
            if s.config == "fw":
                fw_apply(model, s.seed, s.sigma)
                applied = ("fw", s.seed, s.sigma)
            else:
                tl.apply(seed=s.seed, sigma=s.sigma)
                applied = ("tl", s.seed, s.sigma)
        try:
            correctness[idx] = gen_for_current_model()
        finally:
            if applied is None: pass
            elif applied[0] == "fw":  fw_restore(model, applied[1], applied[2])
            else:                     tl.restore()

        acc = float(correctness[idx].mean())
        tag = "base" if s is None else f"{s.config:6s} r={s.rank:2d} sd={s.seed:11d} σ={s.sigma}"
        elapsed = time.time() - overall_t0
        eta = elapsed * (N - idx - 1) / max(1, idx + 1)
        print(f"  [{idx+1:3d}/{N}]  {tag}   acc={acc:.3f}  "
              f"spec_t={time.time()-t0:.1f}s  elapsed={elapsed:.0f}s  eta={eta:.0f}s",
              flush=True)

    np.savez_compressed(args.out,
        correctness=correctness,
        labels=np.array(labels),
        seeds=np.array(seeds_a, dtype=np.int64),
        sigmas=np.array(sigmas_a, dtype=np.float32),
        ranks=np.array(ranks_a, dtype=np.int32),
        scores=np.array(scores_a, dtype=np.float32),
        is_base=np.array(is_base),
        n_problems=len(rows),
        start_idx=args.start_idx,
        max_tokens=args.max_tokens,
    )
    print(f"[+] Saved {args.out}")
    labs = np.array(labels)
    for g in ["base", "medium", "fw"]:
        m = labs == g
        if m.any():
            print(f"  {g:7s}: mean acc / problem = {correctness[m].mean(0).mean():.3f}  ({m.sum()} specialists)")


if __name__ == "__main__":
    main()
