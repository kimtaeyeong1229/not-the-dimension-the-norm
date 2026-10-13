"""
Behavioural evaluation via vLLM: for each of the 61 specialists
(30 medium + 30 FW + 1 base), apply the perturbation, generate on
math500 (300 problems), score per-problem, save a (61, n_problems)
binary correctness matrix.

Reuses src.vllm_engine + src.vllm_worker_extn (imported, not modified).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = "/root/tinylora_with_neuralThicket"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Ensure PYTHONPATH propagates to ray workers spawned by launch_engines.
os.environ["PYTHONPATH"] = (REPO + ":" + os.environ.get("PYTHONPATH", "")).rstrip(":")

# FlashInfer 0.6.x mis-identifies Blackwell (sm_120) as < sm75 in its
# version check.  We use greedy sampling anyway, so just disable the
# FlashInfer sampler and use the native vLLM path.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

# Monkey-patch vllm.utils.find_unimplemented_methods, which has an
# UnboundLocalError when our worker has non-callable attributes (a bug
# introduced in vllm 0.10+).  Replace with a no-op.
import vllm.utils
def _noop_find_unimplemented(self):
    return
vllm.utils.find_unimplemented_methods = _noop_find_unimplemented

import ray
if not ray.is_initialized():
    ray.init(ignore_reinit_error=True,
             runtime_env={"env_vars": {"PYTHONPATH": REPO}})

from src.vllm_engine import TinyLoRALLM, init_tinylora_on_engines, cleanup_engines
from src.model_configs import TINYLORA_CONFIGS
from data_handlers.math500 import MATH500Handler
from specialists import load_top_k

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
MATH500_PATH = os.path.join(REPO, "data", "math-500", "test.jsonl")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K_per_config", type=int, default=30)
    ap.add_argument("--n_problems", type=int, default=300,
                    help="number of math500 problems to evaluate on")
    ap.add_argument("--start_idx", type=int, default=200,
                    help="skip first N rows (those are the RandOpt train split)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_memory", type=float, default=0.85)
    ap.add_argument("--out", type=str,
                    default=os.path.abspath(os.path.join(OUT_DIR, "behavioral.npz")))
    args = ap.parse_args()

    # ---- data ----
    handler = MATH500Handler()
    rows = handler.load_data(path=MATH500_PATH, split="test",
                             max_samples=args.n_problems,
                             start_index=args.start_idx)
    print(f"[+] loaded {len(rows)} math500 problems "
          f"(start_idx={args.start_idx})")

    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=0.0, top_p=1.0,
                                     max_tokens=args.max_tokens, stop=None)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    prompts = []
    for r in rows:
        prompts.append(tok.apply_chat_template(r["messages"], tokenize=False,
                                               add_generation_prompt=True))

    # ---- engine ---- (bypass launch_engines so we can pass max_model_len)
    print(f"[+] Launching vLLM engine with max_model_len=4096 ...")
    engine = ray.remote(num_gpus=1)(TinyLoRALLM).remote(
        model=MODEL_ID,
        tensor_parallel_size=1,
        worker_extension_cls="src.vllm_worker_extn.TinyLoRAWorkerExtension",
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory,
        disable_log_stats=True,
        max_model_len=4096,
    )
    engines = [engine]
    # NOTE: we intentionally do NOT call store_base_weights -- on a 32 GB
    # GPU the model is ~16 GB and a clone would push us OOM.  Instead we
    # use perturb_weights / restore_weights as paired in-place ops; the
    # worker recomputes the delta from (seed, sigma) on restore.
    print(f"[+] vLLM engine ready")

    # The medium-config TinyLoRA gets initialised once; we'll reuse for
    # all medium specialists.  For FW we just call fw_apply_perturbation_from_base.
    cfg = TINYLORA_CONFIGS["medium"]
    info = init_tinylora_on_engines(engines, rank=cfg["rank"], u=cfg["u"],
                                    ntie=cfg["ntie"], seed=42)
    print(f"[+] TinyLoRA init: v_dim={info['v_dim']}  modules={info['modules']}")

    # store_base_weights already called above when engine was created.

    specs = load_top_k(K=args.K_per_config, configs=["medium"], include_fw=True)
    specs_with_base = [None] + specs                  # base = first
    N = len(specs_with_base)
    print(f"[+] {N} specialists (base + {len(specs)})")

    def score_one(outputs):
        """Return per-problem binary correctness (n_problems,) int8."""
        bins = np.zeros(len(outputs), dtype=np.int8)
        for i, o in enumerate(outputs):
            resp = o.outputs[0].text
            gt = rows[i].get("ground_truth")
            try:
                r = float(handler.compute_reward(resp, gt))
            except Exception:
                r = 0.0
            bins[i] = 1 if r > 0.5 else 0
        return bins

    correctness = np.zeros((N, len(rows)), dtype=np.int8)
    labels  = [None] * N
    seeds   = [0]    * N
    sigmas  = [0.0]  * N
    ranks   = [0]    * N
    scores  = [0.0]  * N
    is_base = [False] * N

    overall_t0 = time.time()
    for idx, s in enumerate(specs_with_base):
        t0 = time.time()
        applied = None
        if s is None:
            labels[idx] = "base"; is_base[idx] = True
            # no perturbation
        else:
            labels[idx] = s.config
            seeds[idx]  = s.seed; sigmas[idx] = s.sigma
            ranks[idx]  = s.rank; scores[idx] = s.score
            if s.config == "fw":
                ray.get([e.collective_rpc.remote(
                    "fw_perturb_weights", args=(s.seed, s.sigma)) for e in engines])
                applied = ("fw", s.seed, s.sigma)
            else:
                ray.get([e.collective_rpc.remote(
                    "tl_perturb_weights", args=(s.seed, s.sigma)) for e in engines])
                applied = ("tl", s.seed, s.sigma)

        try:
            outs = ray.get(engines[0].generate.remote(
                prompts, sampling_params, use_tqdm=False))
            correctness[idx] = score_one(outs)
        finally:
            if applied is not None:
                method = applied[0]
                seed, sig = applied[1], applied[2]
                rpc = "fw_restore_weights" if method == "fw" else "tl_restore_weights"
                ray.get([e.collective_rpc.remote(rpc, args=(seed, sig)) for e in engines])

        acc = float(correctness[idx].mean())
        tag = "base" if s is None else f"{s.config:6s} r={s.rank:2d} sd={s.seed:11d} σ={s.sigma}"
        elapsed = time.time() - overall_t0
        eta = elapsed * (N - idx - 1) / max(1, idx + 1)
        print(f"  [{idx+1:3d}/{N}]  {tag}   acc={acc:.3f}  "
              f"spec_t={time.time()-t0:.1f}s  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    cleanup_engines(engines)

    np.savez_compressed(args.out,
        correctness=correctness,
        labels=np.array(labels),
        seeds=np.array(seeds, dtype=np.int64),
        sigmas=np.array(sigmas, dtype=np.float32),
        ranks=np.array(ranks, dtype=np.int32),
        scores=np.array(scores, dtype=np.float32),
        is_base=np.array(is_base),
        n_problems=len(rows),
        start_idx=args.start_idx,
        max_tokens=args.max_tokens,
    )
    print(f"[+] Saved {args.out}")
    print(f"  shape={correctness.shape}  mean_acc={correctness.mean():.3f}")
    # per-group mean accuracy
    labs = np.array(labels)
    for grp in ["base", "medium", "fw"]:
        m = labs == grp
        if m.any():
            print(f"  {grp:7s}: mean acc per problem = "
                  f"{correctness[m].mean(0).mean():.3f}  ({m.sum()} specialists)")


if __name__ == "__main__":
    main()
