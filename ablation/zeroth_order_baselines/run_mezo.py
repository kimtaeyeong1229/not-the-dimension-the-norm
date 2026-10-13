
"""MeZO (zeroth-order) in TinyLoRA subspace.

Compares with zeroth-order estimators such as MeZO, to tell whether the benefit comes
from (a) the subspace, (b) random search + ensembling, or (c) memory/compute
efficiency.

This script runs MeZO in **the same v_dim=12 subspace as Subspace**.
Only the search strategy differs:

  Subspace : sample v N times at random and ensemble the top K
  MeZO       : update v iteratively with zeroth-order gradient estimates, yielding a single v*

**The query budget (= number of forward passes) is matched.** MeZO evaluates f(v+εz) and f(v−εz) per step,
so it uses 2 × n_fit per step. With steps = N/2 this equals Subspace's N × n_fit
(default N=1000 → 500 steps).

`src/run_vllm.py` / `src/vllm_worker_extn.py` are not modified.

  python3 ablation/zeroth_order_baselines/run_mezo.py \
      --seed 42 --steps 500 --output_dir results/ablation/6_zeroth_order/mezo_seed42
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import ray
import torch
from vllm import SamplingParams

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_REPO_ROOT, "src")
for _p in (_REPO_ROOT, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Ray workers do not inherit the driver's sys.path (the engine actor is in src/vllm_engine.py).
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (_REPO_ROOT, _SRC, os.environ.get("PYTHONPATH", "")) if p
)

from model_configs import TINYLORA_CONFIGS
from run_vllm import format_prompts, load_data, score_outputs
from vllm_engine import TinyLoRALLM, cleanup_engines

MEZO_WORKER_EXT = (
    "ablation.zeroth_order_baselines.mezo_worker_extn.MeZOWorkerExtension"
)


def parse_args():
    p = argparse.ArgumentParser(description="MeZO in TinyLoRA subspace (#6)")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--tl_config", default="tiny")
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)

    # MeZO hyperparameters
    p.add_argument("--steps", type=int, default=500,
                   help="Number of updates. query budget = 2 x steps x n_fit "
                        "(default 500 -> same as Subspace N=1000)")
    p.add_argument("--epsilon", type=float, default=0.05,
                   help="Finite-difference perturbation size. Near the middle of the Subspace σ grid")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--eval_every", type=int, default=50,
                   help="Test evaluation interval (steps). 0 means only at the end")

    p.add_argument("--num_engines", type=int, default=2,
                   help="f(v+eps z)/f(v-eps z) within a step are independent, so they run in parallel on 2 engines. "
                        "Steps depend on each other sequentially, so more than 2 gives no gain")
    p.add_argument("--precision", default="bfloat16")
    p.add_argument("--gpu_memory", type=float, default=0.85)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--max_model_len", type=int, default=None)
    p.add_argument("--output_dir", default="results/ablation/6_zeroth_order/mezo")
    return p.parse_args()


def rpc1(engine, method, args=()):
    return ray.get(engine.collective_rpc.remote(method, args=args))[0]


def evaluate_vs(engines, vs, prompts, data, sampling_params, handler):
    """Applies several v, one per engine, and evaluates them **in parallel**.

    The two evaluations within a MeZO step, f(v+eps z) and f(v-eps z), are independent, so
    batching them halves the wall-clock (steps depend on each other sequentially and cannot be parallelized).
    """
    n = len(vs)
    if n > len(engines):
        raise ValueError(f"Not enough engines: {n} evaluations requested, {len(engines)} engines")

    ray.get([engines[i].collective_rpc.remote(
        "tl_apply_v", args=(list(map(float, vs[i])),)) for i in range(n)])
    try:
        outputs = ray.get([
            engines[i].generate.remote(prompts, sampling_params, use_tqdm=False)
            for i in range(n)
        ])
        return [score_outputs(o, data, handler=handler) for o in outputs]
    finally:
        ray.get([engines[i].collective_rpc.remote("tl_restore_v", args=())
                 for i in range(n)])


def evaluate_v(engines, v, prompts, data, sampling_params, handler):
    return evaluate_vs(engines, [v], prompts, data, sampling_params, handler)[0]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    from data_handlers import get_dataset_handler
    from transformers import AutoTokenizer

    handler = get_dataset_handler(args.dataset)
    train_data, test_data = load_data(args.dataset, args.train_samples,
                                      args.test_samples)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    max_tokens = args.max_tokens or handler.default_max_tokens
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    report = {
        "meta": {
            "method": "mezo_subspace",
            "model": args.model,
            "dataset": args.dataset,
            "args": vars(args),
            "start_time": datetime.now().isoformat(),
        }
    }

    engines = []
    try:
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        kwargs = dict(
            model=args.model,
            tensor_parallel_size=1,
            worker_extension_cls=MEZO_WORKER_EXT,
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
        available = int(ray.cluster_resources().get("GPU", 0))
        if available == 0:
            raise RuntimeError("No GPU available to Ray")
        gpu_per_engine = available / args.num_engines if args.num_engines > available else 1
        for i in range(args.num_engines):
            engines.append(ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(**kwargs))
            print(f"  Engine {i} created")

        train_prompts = format_prompts(train_data, tokenizer=tokenizer)
        test_prompts = format_prompts(test_data, tokenizer=tokenizer) if test_data else []

        cfg = TINYLORA_CONFIGS[args.tl_config]
        init_infos = ray.get([
            e.collective_rpc.remote(
                "init_tinylora",
                args=(args.rank, cfg["u"], cfg["ntie"], args.seed, None))
            for e in engines
        ])
        init = init_infos[0][0] if isinstance(init_infos[0], list) else init_infos[0]
        v_dim = init["v_dim"]
        report["init"] = init
        print(f"[init] v_dim={v_dim}")

        ray.get([e.collective_rpc.remote("store_base_weights", args=())
                 for e in engines])

        # ---- base (v=0) ----
        t0 = time.perf_counter()
        base_train = evaluate_v(engines, np.zeros(v_dim), train_prompts,
                                train_data, sampling_params, handler)
        base_test = (evaluate_v(engines, np.zeros(v_dim), test_prompts,
                                test_data, sampling_params, handler)
                     if test_data else None)
        report["base"] = {"train": base_train, "test": base_test}
        print(f"[base] train={base_train:.4f} test={base_test}")

        # ---- MeZO loop ----
        rng = np.random.default_rng(args.seed)
        v = np.zeros(v_dim, dtype=np.float64)
        history = []
        queries = 0

        for step in range(1, args.steps + 1):
            z = rng.standard_normal(v_dim)
            if len(engines) >= 2:
                f_plus, f_minus = evaluate_vs(
                    engines, [v + args.epsilon * z, v - args.epsilon * z],
                    train_prompts, train_data, sampling_params, handler)
            else:
                f_plus = evaluate_v(engines, v + args.epsilon * z, train_prompts,
                                    train_data, sampling_params, handler)
                f_minus = evaluate_v(engines, v - args.epsilon * z, train_prompts,
                                     train_data, sampling_params, handler)
            queries += 2 * len(train_data)

            # Higher score is better, so update in the ascending direction
            grad_est = (f_plus - f_minus) / (2.0 * args.epsilon)
            v = v + args.lr * grad_est * z

            rec = {"step": step, "f_plus": f_plus, "f_minus": f_minus,
                   "grad_est": grad_est, "v_norm": float(np.linalg.norm(v))}

            if args.eval_every and step % args.eval_every == 0:
                rec["train"] = evaluate_v(engines, v, train_prompts, train_data,
                                          sampling_params, handler)
                print(f"  [step {step}/{args.steps}] train={rec['train']:.4f} "
                      f"|v|={rec['v_norm']:.4f} grad={grad_est:+.4f}")
            history.append(rec)

        report["history"] = history
        report["queries"] = queries

        # ---- Final ----
        final_train = evaluate_v(engines, v, train_prompts, train_data,
                                 sampling_params, handler)
        final_test = (evaluate_v(engines, v, test_prompts, test_data,
                                 sampling_params, handler)
                      if test_data else None)
        report["final"] = {
            "train": final_train,
            "test": final_test,
            "v": v.tolist(),
            "v_norm": float(np.linalg.norm(v)),
            "delta_test": (None if final_test is None or base_test is None
                           else final_test - base_test),
        }
        report["wall_clock_sec"] = time.perf_counter() - t0
        print(f"[final] train={final_train:.4f} test={final_test} "
              f"(base {base_test}) |v|={np.linalg.norm(v):.4f}")

        report["meta"]["end_time"] = datetime.now().isoformat()

    finally:
        path = os.path.join(args.output_dir, f"mezo_seed{args.seed}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nSaved: {path}")
        if engines:
            try:
                cleanup_engines(engines)
            except Exception:
                pass


if __name__ == "__main__":
    main()
