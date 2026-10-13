
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tinylora import TinyLoRAModel
from randopt_tinylora import RandOptConfig, TinyLoRARandOpt
from evaluation import GSM8KEvaluator, make_evaluate_fn, make_extract_answer_fn

def get_device(requested: str = "auto") -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return requested

def parse_args():
    parser = argparse.ArgumentParser(description="TinyLoRA-RandOpt Experiment")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k"])
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--train_samples", type=int, default=20)
    parser.add_argument("--test_samples", type=int, default=20)

    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--u", type=int, default=1)
    parser.add_argument("--ntie", type=int, default=1)

    parser.add_argument("--population_size", type=int, default=100)
    parser.add_argument("--sigma_values", type=str, default="0.01,0.05,0.1,0.5,1.0")
    parser.add_argument("--top_k_ratios", type=str, default="0.05,0.1,0.2")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--fw_sigma_values", type=str, default="0.001,0.002,0.005")

    parser.add_argument("--device", type=str, default="auto", help="cpu / cuda / auto")

    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--max_new_tokens", type=int, default=256)

    parser.add_argument("--test_mode", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Run baseline comparison")

    return parser.parse_args()

def load_gsm8k_data(data_path=None, train_samples=20, test_samples=20):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_train = os.path.join(project_root, "data", "gsm8k", "train.json")
    local_test = os.path.join(project_root, "data", "gsm8k", "test.json")

    if os.path.exists(local_train) and os.path.exists(local_test):
        with open(local_train) as f:
            train_data = json.load(f)[:train_samples]
        with open(local_test) as f:
            test_data = json.load(f)[:test_samples]
        print(f"Loaded from local: train={len(train_data)}, test={len(test_data)}")
        return train_data, test_data

    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main")
        def convert(item):
            answer_str = item["answer"]
            gt = answer_str.split("####")[-1].strip() if "####" in answer_str else answer_str
            return {"question": item["question"], "answer": answer_str, "ground_truth": gt}
        train_data = [convert(item) for item in list(ds["train"])[:train_samples]]
        test_data = [convert(item) for item in list(ds["test"])[:test_samples]]
        return train_data, test_data
    except Exception as e:
        print(f"Error loading GSM8K: {e}")
        return create_synthetic_data(train_samples, test_samples)

def create_synthetic_data(train_samples=20, test_samples=20):
    rng = np.random.default_rng(42)
    def make_sample():
        a, b = int(rng.integers(1, 100)), int(rng.integers(1, 100))
        return {
            "question": f"What is {a} + {b}?",
            "answer": f"{a} + {b} = {a+b}. #### {a+b}",
            "ground_truth": str(a + b),
        }
    return [make_sample() for _ in range(train_samples)], [make_sample() for _ in range(test_samples)]

def run_test_mode():
    print("=" * 60)
    print("TEST MODE: Pipeline verification with synthetic model")
    print("=" * 60)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0_q_proj = torch.nn.Linear(16, 16)
            self.layer0_k_proj = torch.nn.Linear(16, 16)
            self.layer0_v_proj = torch.nn.Linear(16, 16)
            self.layer0_up_proj = torch.nn.Linear(16, 32)
            self.layer0_down_proj = torch.nn.Linear(32, 16)
            self.layer1_q_proj = torch.nn.Linear(16, 16)
            self.layer1_k_proj = torch.nn.Linear(16, 16)
            self.layer1_v_proj = torch.nn.Linear(16, 16)
            self.layer1_up_proj = torch.nn.Linear(16, 32)
            self.layer1_down_proj = torch.nn.Linear(32, 16)

        def forward(self, x):
            q = self.layer0_q_proj(x)
            k = self.layer0_k_proj(x)
            v = self.layer0_v_proj(x)
            x = q + k + v
            x = self.layer0_down_proj(torch.relu(self.layer0_up_proj(x)))
            q = self.layer1_q_proj(x)
            k = self.layer1_k_proj(x)
            v = self.layer1_v_proj(x)
            x = q + k + v
            x = self.layer1_down_proj(torch.relu(self.layer1_up_proj(x)))
            return x

    model = TinyModel()
    base_params = sum(p.numel() for p in model.parameters())
    print(f"Base model: {base_params} params")

    print("\n--- Testing weight tying ---")
    for ntie in [1, 2, 5]:
        tinylora = TinyLoRAModel(
            model, rank=2, u=1, ntie=ntie,
            target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
        )
        v_info = tinylora.get_v_param_info()
        print(f"  ntie={ntie}: {tinylora.total_trainable_params()} trainable params, "
              f"{len(v_info)} v groups")
        for vk, info in sorted(v_info.items()):
            print(f"    {vk}: dim={info['dim']}, shared by {info['num_modules']} modules")
        tinylora.remove_hooks()

    tinylora = TinyLoRAModel(
        model, rank=2, u=2, ntie=2,
        target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
    )
    print(f"\nRandOpt test: v_dim={tinylora.get_total_v_dim()}, "
          f"trainable={tinylora.total_trainable_params()}")

    def eval_fn(model, data):
        x = torch.randn(4, 16)
        with torch.no_grad():
            return float(model(x).norm().item())

    data = [{"input": torch.randn(16)} for _ in range(10)]

    config = RandOptConfig(
        population_size=30,
        sigma_values=[0.1, 0.5, 1.0],
        seed=42,
    )
    randopt = TinyLoRARandOpt(tinylora, config)
    randopt.run_sampling(data, eval_fn)

    base_score = eval_fn(tinylora, data)
    density = randopt.compute_solution_density(base_score=base_score)
    print(f"\nBase score: {base_score:.4f}, Solution density δ(0): {density:.4f}")

    print("\n--- Testing Full-Weight RandOpt baseline ---")
    from baselines import FullWeightRandOpt, FullWeightRandOptConfig

    fw_config = FullWeightRandOptConfig(
        population_size=20,
        sigma_values=[0.01, 0.05],
        seed=42,
    )
    fw = FullWeightRandOpt(model, fw_config)
    fw.run_sampling(data, eval_fn)
    fw_density = fw.compute_solution_density(base_score)
    print(f"Full-weight solution density δ(0): {fw_density:.4f}")

    tinylora.remove_hooks()
    print("\n" + "=" * 60)
    print("TEST MODE PASSED")
    print("=" * 60)

def run_full_experiment(args):
    device = get_device(args.device)
    print("=" * 60)
    print("TinyLoRA-RandOpt Experiment")
    print(f"  Model: {args.model_name}")
    print(f"  Device: {device}")
    print(f"  TinyLoRA: rank={args.rank}, u={args.u}, ntie={args.ntie}")
    print(f"  RandOpt: N={args.population_size}")
    print("=" * 60)

    print("\nLoading model...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map=device if device != "cpu" else None,
        trust_remote_code=True,
    )
    if device == "cpu":
        model = model.to(device)
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} params on {device}")

    print("\nApplying TinyLoRA...")
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    tinylora = TinyLoRAModel(
        model, rank=args.rank, u=args.u, ntie=args.ntie,
        target_modules=target_modules, seed=args.seed,
    )
    print(f"Trainable params: {tinylora.total_trainable_params()}")
    print(f"v dimension: {tinylora.get_total_v_dim()}")
    v_info = tinylora.get_v_param_info()
    print(f"v groups: {len(v_info)}")

    print("\nLoading data...")
    train_data, test_data = load_gsm8k_data(args.data_path, args.train_samples, args.test_samples)
    print(f"Train: {len(train_data)}, Test: {len(test_data)}")

    evaluator = GSM8KEvaluator(tokenizer, max_new_tokens=args.max_new_tokens)
    evaluate_fn = make_evaluate_fn(evaluator)
    extract_fn = make_extract_answer_fn(evaluator)

    if args.compare:
        from baselines import run_comparison

        sigma_values = [float(s) for s in args.sigma_values.split(",")]
        fw_sigma_values = [float(s) for s in args.fw_sigma_values.split(",")]
        top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]

        comp_config = {
            "population_size": args.population_size,
            "tl_sigma_values": sigma_values,
            "fw_sigma_values": fw_sigma_values,
            "top_k_ratios": top_k_ratios,
        }
        results = run_comparison(
            model, tinylora, tokenizer,
            train_data, test_data,
            evaluate_fn, extract_fn,
            config=comp_config,
            device=device,
        )
    else:
        sigma_values = [float(s) for s in args.sigma_values.split(",")]
        top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]

        print("\nEvaluating base model...")
        base_acc = evaluate_fn(tinylora, train_data[:min(5, len(train_data))])
        print(f"Base accuracy (sample): {base_acc:.4f}")

        config = RandOptConfig(
            population_size=args.population_size,
            sigma_values=sigma_values,
            top_k_ratios=top_k_ratios,
            seed=args.seed,
            device=device,
        )
        randopt = TinyLoRARandOpt(tinylora, config)

        t0 = time.time()
        randopt.run_sampling(train_data, evaluate_fn)
        print(f"Sampling: {time.time()-t0:.1f}s")

        density = randopt.compute_solution_density(base_score=base_acc)
        print(f"Solution density δ(0): {density:.4f}")

        max_k = max(1, int(len(randopt.perturbation_scores) * max(top_k_ratios)))
        top_k = randopt.select_top_k(k=max_k)
        k_values = sorted(set([1] + [max(1, int(len(randopt.perturbation_scores) * r)) for r in top_k_ratios]))

        ensemble_res = randopt.run_ensemble_evaluation(
            test_data, evaluate_fn, extract_fn, top_k, k_values=k_values,
        )

        results = {
            "args": vars(args),
            "base_accuracy": base_acc,
            "solution_density_0": density,
            "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
            "sigma_stats": {str(k): v for k, v in randopt.sigma_stats.items()},
        }

    output_dir = os.path.join(
        args.output_dir,
        f"{args.dataset}_{args.model_name.split('/')[-1]}_u{args.u}_ntie{args.ntie}",
    )
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_dir}")

    tinylora.remove_hooks()
    return results

def main():
    args = parse_args()
    if args.test_mode:
        run_test_mode()
    else:
        run_full_experiment(args)

if __name__ == "__main__":
    main()
