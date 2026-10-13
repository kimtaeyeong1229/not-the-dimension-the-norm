
"""Efficiency cost measurement wrapper.

Imports the functions of `src/run_vllm.py` (run_sampling / run_ensemble /
load_data / format_prompts) **as is**, without modifying it, and collects wall-clock and
memory for each stage. The perturbation/ensemble path is the same as in the main experiments, so the measurements reflect the actual run cost.

Measured stages
  1. Search dimension  : v_dim (Subspace) vs #params (FW-RandOpt)
  2. One-time SVD init: total wall-clock + per-layer SVD breakdown
  3. Perturbation step: perturb/restore wall-clock (weight update component)
  4. Search wall-clock: throughput of the real sampling loop over N steps (= N x n_fit forward passes)
  5. Ensemble inference: top-K re-evaluation wall-clock
  6. peak GPU mem   : torch.cuda.max_memory_allocated (worker RPC)

Usage
  python3 ablation/adaptation_and_inference_cost/bench_cost.py --method tl --population_size 40 --train_samples 200 \
      --num_engines 2 --gpu_memory 0.40 --output_dir results/ablation/2_cost/tl_seed42
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import ray
import torch
from vllm import SamplingParams

# This file lives in ablation/adaptation_and_inference_cost/ and reuses the src/ modules
# (run_vllm, vllm_engine, model_configs) without modification.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_REPO_ROOT, "src")
for _p in (_REPO_ROOT, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Ray workers do not inherit the driver's sys.path. The engine actor (TinyLoRALLM) is
# in src/vllm_engine.py, so it must be passed via PYTHONPATH for workers to import it.
# (When this file was inside src/, the script directory was registered automatically.)
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (_REPO_ROOT, _SRC, os.environ.get("PYTHONPATH", "")) if p
)

from model_configs import TINYLORA_CONFIGS
from run_vllm import (
    format_prompts,
    load_data,
    run_ensemble,
    run_sampling,
    score_outputs,
)
from vllm_engine import TinyLoRALLM, cleanup_engines

BENCH_WORKER_EXT = (
    "ablation.adaptation_and_inference_cost.bench_worker_extn.BenchWorkerExtension"
)


def parse_args():
    p = argparse.ArgumentParser(description="Subspace efficiency-cost benchmark (#2)")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--method", default="tl", choices=["tl", "fw"],
                   help="tl=Subspace(TinyLoRA-RandOpt), fw=Full-Weight RandOpt")
    p.add_argument("--tl_config", default="tiny")
    p.add_argument("--rank", type=int, default=2)

    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--population_size", type=int, default=40,
                   help="Reduced population for cost measurement (total search time is extrapolated linearly)")
    p.add_argument("--extrapolate_to", type=int, default=1000,
                   help="Target N (paper population) to extrapolate to")
    p.add_argument("--sigma_values", default=None,
                   help="Default: tl=0.01,0.05,0.1,0.5,1.0 / fw=0.001,0.002,0.005")
    p.add_argument("--ensemble_k", default="1,10,40",
                   help="List of K values for measuring ensemble inference cost")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_engines", type=int, default=2)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", default="bfloat16")
    p.add_argument("--gpu_memory", type=float, default=0.40)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--max_model_len", type=int, default=None)
    p.add_argument("--perturb_repeats", type=int, default=5)
    p.add_argument("--skip_ensemble", action="store_true")
    p.add_argument("--output_dir", default="results/ablation/2_cost/bench")
    return p.parse_args()


def launch_bench_engines(args):
    """Same as vllm_engine.launch_engines, but swaps in the benchmark worker extension."""
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    available_gpus = int(ray.cluster_resources().get("GPU", 0))
    if available_gpus == 0:
        raise RuntimeError("No GPU available to Ray")
    gpu_per_engine = (
        available_gpus / args.num_engines
        if args.num_engines > available_gpus and args.tp == 1
        else args.tp
    )

    engines = []
    for i in range(args.num_engines):
        kwargs = dict(
            model=args.model,
            tensor_parallel_size=args.tp,
            worker_extension_cls=BENCH_WORKER_EXT,
            dtype=args.precision,
            enforce_eager=True,
            gpu_memory_utilization=args.gpu_memory,
            disable_log_stats=True,
        )
        swap_gb = os.environ.get("VLLM_SWAP_SPACE_GB")
        if swap_gb is not None:
            kwargs["swap_space"] = float(swap_gb)
        if args.max_model_len is not None:
            kwargs["max_model_len"] = args.max_model_len
        if args.tp > 1:
            kwargs["distributed_executor_backend"] = "ray"
        engines.append(ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(**kwargs))
        print(f"  Engine {i} created")

    ray.get([e.collective_rpc.remote("store_base_weights", args=()) for e in engines])
    print(f"All {args.num_engines} engines ready")
    return engines


def rpc1(engine, name, args_tuple=()):
    """Single collective_rpc to engine 0 (unpacks the returned worker list)."""
    out = ray.get(engine.collective_rpc.remote(name, args=args_tuple))
    return out[0] if isinstance(out, list) else out


def gpu_process_mem_mb():
    """Total GPU memory of container processes (as seen by nvidia-smi)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=used_memory",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return sum(int(x) for x in out.split() if x.strip().isdigit())
    except Exception:
        return None


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.sigma_values:
        sigma_values = [float(s) for s in args.sigma_values.split(",")]
    elif args.method == "tl":
        sigma_values = [0.01, 0.05, 0.1, 0.5, 1.0]
    else:
        sigma_values = [0.001, 0.002, 0.005]

    tl_cfg = TINYLORA_CONFIGS[args.tl_config]

    report = {
        "meta": {
            "method": args.method,
            "model": args.model,
            "dataset": args.dataset,
            "args": vars(args),
            "sigma_values": sigma_values,
            "start_time": datetime.now().isoformat(),
            "host": platform.node(),
            "torch": torch.__version__,
        }
    }

    # ---- Data ----
    from data_handlers import get_dataset_handler
    from transformers import AutoTokenizer

    handler = get_dataset_handler(args.dataset)
    train_data, test_data = load_data(args.dataset, args.train_samples, args.test_samples)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_prompts = format_prompts(train_data, tokenizer=tokenizer)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    print(f"Data: train={len(train_data)}, test={len(test_data)}")

    max_tokens = args.max_tokens or handler.default_max_tokens
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    # ---- Engines ----
    t0 = time.perf_counter()
    engines = launch_bench_engines(args)
    report["engine_startup_sec"] = time.perf_counter() - t0

    try:
        # ---- 1. Search dimension ----
        params = rpc1(engines[0], "count_params")
        report["params"] = params
        report["mem_after_engine_init"] = rpc1(engines[0], "get_mem_stats")
        report["mem_after_engine_init"]["nvidia_smi_mb"] = gpu_process_mem_mb()

        # ---- 2. One-time SVD init ----
        rpc1(engines[0], "reset_peak_mem")
        init_infos = ray.get([
            e.collective_rpc.remote(
                "time_init_tinylora",
                args=(args.rank, tl_cfg["u"], tl_cfg["ntie"], args.seed, None),
            )
            for e in engines
        ])
        init_info = init_infos[0][0] if isinstance(init_infos[0], list) else init_infos[0]
        report["init"] = init_info
        report["init"]["all_engines_wall_clock_sec"] = [
            (x[0] if isinstance(x, list) else x)["init_wall_clock_sec"] for x in init_infos
        ]
        report["mem_after_init"] = rpc1(engines[0], "get_mem_stats")
        print(f"[init] v_dim={init_info['v_dim']} "
              f"wall_clock={init_info['init_wall_clock_sec']:.3f}s")

        report["svd_breakdown"] = rpc1(engines[0], "svd_breakdown", (args.rank, None))
        print(f"[svd] pure-SVD total={report['svd_breakdown']['svd_total_sec']:.3f}s "
              f"over {report['svd_breakdown']['n_layers']} layers")

        # ---- 3. Perturbation step (weight update) cost ----
        rpc1(engines[0], "reset_peak_mem")
        report["perturb_cost"] = rpc1(
            engines[0], "time_perturb",
            (args.method, 12345, float(sigma_values[len(sigma_values) // 2]),
             args.perturb_repeats),
        )
        report["mem_after_perturb"] = rpc1(engines[0], "get_mem_stats")
        print(f"[perturb] {args.method} perturb={report['perturb_cost']['perturb_mean_sec']*1e3:.2f}ms "
              f"restore={report['perturb_cost']['restore_mean_sec']*1e3:.2f}ms")

        # ---- 4. Search (sampling) wall-clock ----
        # FW is measured after resetting to the base weights (same procedure as run_vllm)
        if args.method == "fw":
            ray.get([e.collective_rpc.remote("reset_to_base_weights", args=()) for e in engines])

        ray.get([e.collective_rpc.remote("reset_peak_mem", args=()) for e in engines])
        t0 = time.perf_counter()
        scores = run_sampling(
            engines, train_prompts, train_data, sampling_params,
            args.population_size, sigma_values,
            perturb_method=args.method, seed=args.seed,
            checkpoint_dir=None, handler=handler,
        )
        search_sec = time.perf_counter() - t0

        n_forward = args.population_size * len(train_data)
        report["search"] = {
            "population_size": args.population_size,
            "n_fit": len(train_data),
            "forward_passes": n_forward,
            "wall_clock_sec": search_sec,
            "sec_per_step": search_sec / args.population_size,
            "steps_per_sec": args.population_size / search_sec,
            "forward_passes_per_sec": n_forward / search_sec,
            "extrapolated_to_N": args.extrapolate_to,
            "extrapolated_wall_clock_sec": search_sec / args.population_size * args.extrapolate_to,
            "best_train_score": max(scores.values()) if scores else None,
            "num_engines": args.num_engines,
            "max_tokens": max_tokens,
        }
        report["mem_after_search"] = rpc1(engines[0], "get_mem_stats")
        report["mem_after_search"]["nvidia_smi_mb"] = gpu_process_mem_mb()
        print(f"[search] {search_sec:.1f}s for N={args.population_size} "
              f"-> {report['search']['sec_per_step']:.2f}s/step, "
              f"extrapolated N={args.extrapolate_to}: "
              f"{report['search']['extrapolated_wall_clock_sec']/3600:.2f}h")

        # ---- 5. Ensemble inference cost ----
        if not args.skip_ensemble:
            k_values = sorted({int(k) for k in args.ensemble_k.split(",")})
            k_values = [k for k in k_values if k <= len(scores)]
            if k_values:
                top_sorted = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                top_k = [(s, sig, sc) for (s, sig), sc in top_sorted[:max(k_values)]]

                ray.get([e.collective_rpc.remote("reset_peak_mem", args=()) for e in engines])
                t0 = time.perf_counter()
                ens_res, _ = run_ensemble(
                    engines, test_prompts, test_data, sampling_params,
                    top_k, perturb_method=args.method,
                    k_values=k_values, handler=handler,
                )
                ens_sec = time.perf_counter() - t0
                max_k = max(k_values)
                report["ensemble"] = {
                    "k_values": k_values,
                    "max_k": max_k,
                    "n_test": len(test_data),
                    "wall_clock_sec": ens_sec,
                    "sec_per_model": ens_sec / max_k,
                    "sec_per_model_per_sample": ens_sec / max_k / max(1, len(test_data)),
                    "accuracy": {str(k): v["accuracy"] for k, v in ens_res.items()},
                }
                report["mem_after_ensemble"] = rpc1(engines[0], "get_mem_stats")
                print(f"[ensemble] {ens_sec:.1f}s for K<={max_k} on {len(test_data)} samples")

        report["meta"]["end_time"] = datetime.now().isoformat()

    finally:
        path = os.path.join(args.output_dir, f"cost_{args.method}_seed{args.seed}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nSaved: {path}")
        try:
            cleanup_engines(engines)
        except Exception:
            pass


if __name__ == "__main__":
    main()
