"""Runner for the norm-matched control.

Uses the same search protocol as Subspace (N random v, sigma grid, top-K majority vote)
and changes only the v -> dW map.

  --mode none        reproduces the original R2 (dense Gaussian, no normalization)
  --mode global      one global scalar matches the mean ||dW|| to the orthogonal frame
  --mode per_module  matches ||dW_m|| to the orthogonal frame per module (also removes size dependence)

Usage:
  python3 ablation/norm_matched_control/run_norm_matched.py \
    --mode per_module --seed 42 --population_size 1000 \
    --num_engines 2 --gpu_memory 0.40 \
    --output_dir results/ablation/norm_matched_control/per_module_seed42
"""

import argparse
import json
import os
import sys
from datetime import datetime
from math import ceil

import numpy as np
import ray
from vllm import SamplingParams

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

WORKER_EXT = "ablation.norm_matched_control.nm_engine.NMWorker"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--mode", type=str, required=True,
                   choices=["none", "global", "per_module"])
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--ntie", type=int, default=10)
    p.add_argument("--map_type", default="mp", choices=["mp", "m"])
    p.add_argument("--population_size", type=int, default=1000)
    p.add_argument("--sigma_values", type=str, default="0.01,0.05,0.1,0.5,1.0")
    p.add_argument("--top_k_ratios", type=str, default="0.01,0.04,0.05,0.1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_engines", type=int, default=2)
    p.add_argument("--gpu_memory", type=float, default=0.40)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    sigmas = [float(x) for x in args.sigma_values.split(",")]
    ratios = [float(x) for x in args.top_k_ratios.split(",")]

    from data_handlers import get_dataset_handler
    from run_vllm import load_data, format_prompts, score_outputs, run_ensemble
    from transformers import AutoTokenizer
    from vllm import LLM

    handler = get_dataset_handler(args.dataset)
    train_data, test_data = load_data(args.dataset, args.train_samples, args.test_samples)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_prompts = format_prompts(train_data, tokenizer=tok)
    test_prompts = format_prompts(test_data, tokenizer=tok)
    max_tokens = args.max_tokens or handler.default_max_tokens
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    print(f"[nm] mode={args.mode} train={len(train_data)} test={len(test_data)} "
          f"max_tokens={max_tokens}", flush=True)

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    n_gpu = int(ray.cluster_resources().get("GPU", 0))
    gpu_per = n_gpu / args.num_engines if args.num_engines > n_gpu else 1

    class NMLLM(LLM):
        def __init__(self, *a, **kw):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            super().__init__(*a, **kw)

    kwargs = dict(model=args.model, tensor_parallel_size=1,
                  worker_extension_cls=WORKER_EXT, dtype="bfloat16",
                  enforce_eager=True, gpu_memory_utilization=args.gpu_memory,
                  disable_log_stats=True)
    swap = os.environ.get("VLLM_SWAP_SPACE_GB")
    if swap is not None:
        kwargs["swap_space"] = float(swap)

    engines = []
    for i in range(args.num_engines):
        e = ray.remote(num_gpus=gpu_per)(NMLLM).remote(**kwargs)
        ray.get(e.collective_rpc.remote("store_base_weights", args=()))
        engines.append(e)
        print(f"  engine {i} ready", flush=True)
    ne = len(engines)

    info = ray.get(engines[0].collective_rpc.remote(
        "init_norm_matched", args=(args.mode, args.rank, args.ntie, args.seed, None, args.map_type)))
    for e in engines[1:]:
        ray.get(e.collective_rpc.remote(
            "init_norm_matched", args=(args.mode, args.rank, args.ntie, args.seed, None, args.map_type)))
    i0 = info[0] if isinstance(info, list) else info
    print(f"[nm] v_dim={i0['v_dim']} modules={i0['modules']} "
          f"mean_ref={i0['mean_ref_norm']:.3f} mean_mp={i0['mean_mp_norm']:.3f} "
          f"alpha={i0['alpha_example']:.3e}", flush=True)

    base = ray.get(engines[0].generate.remote(test_prompts, sp, use_tqdm=False))
    base_test = score_outputs(base, test_data, handler=handler)
    base_tr = ray.get(engines[0].generate.remote(train_prompts, sp, use_tqdm=False))
    base_train = score_outputs(base_tr, train_data, handler=handler)
    print(f"[nm] base train={base_train:.4f} test={base_test:.4f}", flush=True)

    rng = np.random.default_rng(args.seed)
    seeds = rng.choice(2 ** 31, size=args.population_size, replace=False).tolist()
    sig = [sigmas[i % len(sigmas)] for i in range(args.population_size)]

    scores = {}
    nb = ceil(args.population_size / ne)
    import time
    t0 = time.time()
    for b in range(nb):
        s, e_ = b * ne, min((b + 1) * ne, args.population_size)
        batch = [(seeds[i], sig[i]) for i in range(s, e_)]
        ray.get([engines[i].collective_rpc.remote("nm_perturb_weights", args=(int(sd), sg))
                 for i, (sd, sg) in enumerate(batch)])
        outs = ray.get([engines[i].generate.remote(train_prompts, sp, use_tqdm=False)
                        for i in range(len(batch))])
        ray.get([engines[i].collective_rpc.remote("nm_restore_weights", args=(int(sd), sg))
                 for i, (sd, sg) in enumerate(batch)])
        for i, (sd, sg) in enumerate(batch):
            scores[(sd, sg)] = score_outputs(outs[i], train_data, handler=handler)
        if (b + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  [{e_}/{args.population_size}] best={max(scores.values()):.4f} "
                  f"({el:.0f}s)", flush=True)
        del outs

    d0 = sum(1 for v in scores.values() if v >= base_train) / len(scores)
    srt = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    max_k = max(1, int(len(scores) * max(ratios)))
    topk = [(s, g, v) for (s, g), v in srt[:max_k]]
    kvals = sorted(set([1] + [max(1, int(len(scores) * r)) for r in ratios]))

    ens, ens_resp = run_ensemble(engines, test_prompts, test_data, sp, topk,
                                 perturb_method="nm", k_values=kvals, handler=handler)
    # save test responses of the top-K candidates (for paired comparison across arms on the same items)
    with open(os.path.join(args.output_dir, "responses.json"), "w") as f:
        json.dump({str(k): v for k, v in ens_resp.items()}, f)

    res = {
        "mode": args.mode, "args": vars(args), "init": i0,
        "base_train_accuracy": base_train, "base_test_accuracy": base_test,
        "solution_density_0": d0,
        "best_train_score": topk[0][2] if topk else 0,
        "ensemble_results": {str(k): v for k, v in ens.items()},
        "all_scores": [{"seed": int(s), "sigma": float(g), "score": float(v)}
                       for (s, g), v in scores.items()],
        "end_time": datetime.now().isoformat(),
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    best = max(ens.items(), key=lambda x: x[1]["accuracy"])
    print(f"\n[nm] mode={args.mode} base={base_test:.4f} d0={d0:.4f} "
          f"best_ens=K{best[0]}:{best[1]['accuracy']:.4f}", flush=True)

    for e in engines:
        try:
            ray.kill(e)
        except Exception:
            pass
    ray.shutdown()


if __name__ == "__main__":
    main()
