
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_vllm import (
    load_data, format_prompts, run_ensemble,
    compute_sigma_stats, compute_solution_density,
    BENCHMARK_PATHS,
)
from data_handlers import get_dataset_handler
from model_configs import TINYLORA_CONFIGS
from vllm_engine import launch_engines, init_tinylora_on_engines, cleanup_engines

import ray
from vllm import SamplingParams

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--n_subset", type=int, default=1000)
    parser.add_argument("--num_engines", type=int, default=1)
    parser.add_argument("--gpu_memory", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k_ratios", type=str, default="0.01,0.04,0.05,0.1")
    args = parser.parse_args()

    handler = get_dataset_handler(args.dataset)
    top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]
    steps_dir = os.path.join(args.results_dir, "steps")
    out_dir = os.path.join(args.results_dir, f"steps_n{args.n_subset}")
    os.makedirs(out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    _, test_data = load_data(args.dataset, 200)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    max_tokens = handler.default_max_tokens

    print(f"Dataset: {args.dataset}, test={len(test_data)}, max_tokens={max_tokens}")
    print(f"N subset: {args.n_subset}")

    engines = launch_engines(
        args.num_engines, args.model, "bfloat16",
        tensor_parallel_size=1, gpu_memory_utilization=args.gpu_memory,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    with open(f"{steps_dir}/base_eval.json") as f:
        base = json.load(f)
    base_train = base["base_train_accuracy"]
    print(f"Base: train={base_train:.4f}, test={base['base_test_accuracy']:.4f}")

    for cfg_name in ['ultra_tiny', 'tiny', 'small', 'medium', 'large', 'fw_randopt']:
        fname = f'tl_randopt_{cfg_name}.json' if cfg_name != 'fw_randopt' else 'fw_randopt.json'
        path = f'{steps_dir}/{fname}'
        if not os.path.exists(path):
            continue

        with open(path) as f:
            d = json.load(f)

        all_scores = d.get('all_scores', [])
        if not all_scores:
            continue

        scores_n = all_scores[:args.n_subset]
        scores_dict = {(s['seed'], s['sigma']): s['score'] for s in scores_n}

        density_0 = sum(1 for s in scores_dict.values() if s >= base_train) / len(scores_dict)
        sorted_scores = sorted(scores_n, key=lambda x: x['score'], reverse=True)

        max_k = max(1, int(len(scores_n) * max(top_k_ratios)))
        top_k = [(int(s['seed']), float(s['sigma']), float(s['score'])) for s in sorted_scores[:max_k]]
        k_values = sorted(set(
            [1] + [max(1, int(len(scores_n) * r)) for r in top_k_ratios]
        ))

        print(f"\n--- {cfg_name} (N={args.n_subset}) ---")
        print(f"  δ(0)={density_0:.4f}, best={top_k[0][2]:.4f}, top_k={len(top_k)}")

        perturb_method = "fw" if cfg_name == "fw_randopt" else "tl"
        if cfg_name != "fw_randopt":
            tl_cfg = TINYLORA_CONFIGS[cfg_name]
            init_tinylora_on_engines(
                engines, rank=tl_cfg["rank"], u=tl_cfg["u"],
                ntie=tl_cfg["ntie"], seed=args.seed,
            )

        ensemble_res, ensemble_responses = run_ensemble(
            engines, test_prompts, test_data, sampling_params,
            top_k, perturb_method=perturb_method, k_values=k_values,
            handler=handler,
        )

        for k, v in ensemble_res.items():
            print(f"  K={k}: avg_reward={v['accuracy']:.4f}")

        result = {
            'v_dim': d.get('v_dim'),
            'config': d.get('config'),
            'solution_density_0': density_0,
            'best_train_score': top_k[0][2],
            'ensemble_results': {str(k): v for k, v in ensemble_res.items()},
            'top_k': [{'seed': s, 'sigma': sig, 'score': sc} for s, sig, sc in top_k[:100]],
            'all_scores': scores_n,
            'n_subset': args.n_subset,
        }
        with open(f'{out_dir}/{fname}', 'w') as f:
            json.dump(result, f, indent=2, default=str)

        resp_dir = os.path.join(args.results_dir, f"responses_n{args.n_subset}")
        os.makedirs(resp_dir, exist_ok=True)
        resp_fname = f"tl_randopt_{cfg_name}_responses.json" if cfg_name != "fw_randopt" else "fw_randopt_responses.json"
        with open(f'{resp_dir}/{resp_fname}', 'w') as f:
            json.dump({str(k): v for k, v in ensemble_responses.items()}, f)

    cleanup_engines(engines)
    print("\nDone!")

if __name__ == "__main__":
    main()
