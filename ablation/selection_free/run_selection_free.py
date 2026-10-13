"""E1: selection-free ensemble vs fitness-selected ensemble.

Hypothesis - fitness search effectively determines only sigma. Directions are indistinguishable
from random (PR-selectivity 0.997), so with sigma matched, a majority vote over K perturbations
**drawn at random without scoring** should match top-K selection.

Design
----
- Cell: Qwen2.5-0.5B-Instruct x GSM8K (same init as the n200 run of #1: tiny, same seed)
- Reference (selected arm): ensemble_results of results/ablation/train_split_sensitivity/n200_seed{s}
  (train fitness top-K from an N=1000 mixed-sigma pool)
- This experiment (selection-free arm): for each sigma in {0.01, 0.05, 0.1}, draw **K=100 entirely new random
  seeds** (zero scoring) and take a majority vote for K in {1,10,40,50,100}
- Criterion: hypothesis holds if K=50/100 at the best selection-free sigma is within +-1.5%p of the selected arm;
  rejected if it is 3%p or more worse

Note: perturbation seeds are fresh random numbers unrelated to the n200 run (offset 1_000_003),
so not a single bit of train split information enters.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")

from vllm import SamplingParams


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--seed", type=int, required=True,
                   help="TinyLoRA init seed - must match the paired n200 run")
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--sigmas", default="0.01,0.05,0.1")
    p.add_argument("--k_max", type=int, default=100)
    p.add_argument("--k_values", default="1,10,40,50,100")
    p.add_argument("--num_engines", type=int, default=2)
    p.add_argument("--gpu_memory", type=float, default=0.40)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "results.json")
    if os.path.exists(out_path):
        print(f"[e1] {out_path} already exists - skip")
        return

    from data_handlers import get_dataset_handler
    from run_vllm import load_data, format_prompts, score_outputs, run_ensemble
    from vllm_engine import launch_engines, init_tinylora_on_engines, cleanup_engines
    from transformers import AutoTokenizer

    sigmas = [float(x) for x in args.sigmas.split(",")]
    k_values = [int(x) for x in args.k_values.split(",")]

    handler = get_dataset_handler(args.dataset)
    # train_n=200 required: for datasets that split one file into train/test (countdown, math500),
    # test = file[train_n:], so it must align with the perturbation runner (train=200) (train itself is unused - selection-free)
    _, test_data = load_data(args.dataset, 200, args.test_samples)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    test_prompts = format_prompts(test_data, tokenizer=tok)
    sp = SamplingParams(temperature=0.0, max_tokens=handler.default_max_tokens)
    print(f"[e1] seed={args.seed} test={len(test_data)} "
          f"max_tokens={handler.default_max_tokens}", flush=True)

    engines = launch_engines(
        num_engines=args.num_engines, model_name=args.model,
        gpu_memory_utilization=args.gpu_memory,
    )
    # same frozen (U,S,V,P) as the n200 run: tiny + same init seed
    info = init_tinylora_on_engines(engines, rank=2, u=1, ntie=10, seed=args.seed)

    import ray
    base_out = ray.get(engines[0].generate.remote(test_prompts, sp, use_tqdm=False))
    base_acc = score_outputs(base_out, test_data, handler=handler)
    print(f"[e1] base test = {base_acc:.4f}", flush=True)

    # fresh random seeds without scoring (stream unrelated to n200)
    rng = np.random.default_rng(1_000_003 + args.seed)

    results = {}
    import time
    for sigma in sigmas:
        seeds = rng.choice(2 ** 31, size=args.k_max, replace=False)
        random_list = [(int(s), float(sigma), 0.0) for s in seeds]
        print(f"[e1] sigma={sigma}: starting ensemble of {args.k_max} random", flush=True)
        t0 = time.time()
        ens, _ = run_ensemble(
            engines, test_prompts, test_data, sp, random_list,
            perturb_method="tl", k_values=k_values, handler=handler,
        )
        el = time.time() - t0
        acc = {str(k): v["accuracy"] for k, v in ens.items()}
        results[str(sigma)] = {"accuracies": acc, "seconds": el,
                               "seeds": [int(s) for s in seeds]}
        print(f"[e1] sigma={sigma} done ({el:.0f}s): " +
              " ".join(f"K{k}={v['accuracy']:.4f}" for k, v in sorted(
                  ens.items(), key=lambda x: int(x[0]))), flush=True)

    # include the paired selected-arm numbers (for comparison)
    sel_path = (f"/workspace/results/ablation/train_split_sensitivity/n200_seed{args.seed}"
                f"/Qwen2.5-0.5B-Instruct_gsm8k/results.json")
    selected = None
    if os.path.exists(sel_path):
        d = json.load(open(sel_path))
        selected = {
            "base_test": d["base_test_accuracy"],
            "ensemble_results": {k: v["accuracy"] for k, v in
                                 d["tinylora_randopt"]["tiny"]["ensemble_results"].items()},
        }

    out = {
        "args": vars(args), "tl_info": info, "base_test_accuracy": base_acc,
        "selection_free": results, "selected_arm_n200": selected,
        "end_time": datetime.now().isoformat(),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[e1] saved: {out_path}", flush=True)
    cleanup_engines(engines)


if __name__ == "__main__":
    main()
