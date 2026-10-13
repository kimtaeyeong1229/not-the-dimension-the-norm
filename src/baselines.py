
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from randopt_tinylora import RandOptConfig, TinyLoRARandOpt

@dataclass
class FullWeightRandOptConfig:
    population_size: int = 100
    sigma_values: list = field(default_factory=lambda: [0.001, 0.002, 0.005])
    top_k_ratios: list = field(default_factory=lambda: [0.01, 0.05, 0.1])
    seed: int = 42
    device: str = "cpu"

class FullWeightRandOpt:

    def __init__(self, model: nn.Module, config: FullWeightRandOptConfig):
        self.model = model
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.device = config.device

        self.param_count = sum(
            p.numel() for p in model.parameters() if p.dtype in (torch.float32, torch.float16, torch.bfloat16)
        )

        self.perturbation_scores = {}
        self.sigma_stats = {}

    def _perturb_weights(self, seed: int, sigma: float):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for p in self.model.parameters():
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32, device="cpu")
            p.data.add_(sigma * noise.to(p.device, p.dtype))

    def _restore_weights(self, seed: int, sigma: float):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for p in self.model.parameters():
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32, device="cpu")
            p.data.add_(-sigma * noise.to(p.device, p.dtype))

    def run_sampling(self, eval_data, evaluate_fn, verbose=True):
        seeds = self.rng.choice(
            2**31, size=self.config.population_size, replace=False
        ).tolist()

        total = len(seeds) * len(self.config.sigma_values)
        if verbose:
            print(f"Full-Weight RandOpt Sampling")
            print(f"  params={self.param_count:,}, population={self.config.population_size}")
            print(f"  sigmas={self.config.sigma_values}")
            print(f"  Total evaluations: {total}")

        self.perturbation_scores = {}
        iterator = tqdm(
            [(s, sig) for s in seeds for sig in self.config.sigma_values],
            desc="FW-RandOpt",
            disable=not verbose,
        )

        for seed_val, sigma in iterator:
            self._perturb_weights(seed_val, sigma)
            score = evaluate_fn(self.model, eval_data)
            self._restore_weights(seed_val, sigma)
            self.perturbation_scores[(seed_val, sigma)] = score
            iterator.set_postfix({"score": f"{score:.4f}", "σ": sigma})

        self._compute_sigma_stats(verbose)
        return self.perturbation_scores

    def _compute_sigma_stats(self, verbose=True):
        self.sigma_stats = {}
        for sigma in self.config.sigma_values:
            scores = [s for (_, sig), s in self.perturbation_scores.items() if sig == sigma]
            if scores:
                self.sigma_stats[sigma] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "max": float(np.max(scores)),
                    "min": float(np.min(scores)),
                }
        if verbose:
            print("\nFull-Weight RandOpt per-sigma stats:")
            for sigma, stats in sorted(self.sigma_stats.items()):
                print(f"  σ={sigma}: mean={stats['mean']:.4f} ±{stats['std']:.4f}")

    def select_top_k(self, k: int):
        sorted_p = sorted(self.perturbation_scores.items(), key=lambda x: x[1], reverse=True)
        return [(s, sig, sc) for (s, sig), sc in sorted_p[:k]]

    def compute_solution_density(self, base_score: float, margin: float = 0.0):
        improving = sum(1 for s in self.perturbation_scores.values() if s >= base_score + margin)
        total = len(self.perturbation_scores)
        return improving / total if total > 0 else 0.0

class TinyLoRATrainer:

    def __init__(
        self,
        tinylora_model,
        tokenizer,
        lr: float = 1e-3,
        num_samples: int = 4,
        max_new_tokens: int = 256,
        device: str = "cpu",
    ):
        self.model = tinylora_model
        self.tokenizer = tokenizer
        self.lr = lr
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.device = device

        self.optimizer = torch.optim.Adam(
            tinylora_model.v_params.values(), lr=lr
        )

    def train_epoch(self, train_data, reward_fn, verbose=True):
        total_reward = 0
        count = 0

        iterator = tqdm(train_data, desc="Training", disable=not verbose)
        for sample in iterator:
            prompt = sample["question"]
            ground_truth = sample.get("ground_truth", sample.get("answer", ""))

            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            rewards = []
            log_probs_list = []

            for _ in range(self.num_samples):
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.95,
                    )

                generated = outputs[0][inputs["input_ids"].shape[1]:]
                response = self.tokenizer.decode(generated, skip_special_tokens=True)
                reward = reward_fn(response, ground_truth)
                rewards.append(reward)

                with torch.enable_grad():
                    model_out = self.model(outputs, labels=outputs)
                    log_probs_list.append(-model_out.loss)

            rewards_tensor = torch.tensor(rewards, device=self.device)
            baseline = rewards_tensor.mean()

            loss = 0
            for r, lp in zip(rewards_tensor, log_probs_list):
                loss += -(r - baseline) * lp

            if isinstance(loss, torch.Tensor) and loss.requires_grad:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            total_reward += sum(rewards)
            count += len(rewards)
            iterator.set_postfix({"avg_reward": f"{total_reward/count:.4f}"})

        return total_reward / count if count > 0 else 0.0

def run_comparison(
    model,
    tinylora_model,
    tokenizer,
    train_data,
    test_data,
    evaluate_fn,
    extract_answer_fn,
    config: dict = None,
    device: str = "cpu",
):
    if config is None:
        config = {}

    results = {}
    timings = {}

    print("\n" + "=" * 50)
    print("Evaluating BASE MODEL (no adaptation)")
    print("=" * 50)
    t0 = time.time()
    base_score = evaluate_fn(model, test_data)
    timings["base"] = time.time() - t0
    results["base"] = {"accuracy": base_score}
    print(f"Base accuracy: {base_score:.4f} ({timings['base']:.1f}s)")

    print("\n" + "=" * 50)
    print("Method 1: TinyLoRA-RandOpt (OURS)")
    print("=" * 50)

    tl_config = RandOptConfig(
        population_size=config.get("population_size", 50),
        sigma_values=config.get("tl_sigma_values", [0.01, 0.05, 0.1, 0.5, 1.0]),
        top_k_ratios=config.get("top_k_ratios", [0.05, 0.1]),
        seed=42,
        device=device,
    )
    tl_randopt = TinyLoRARandOpt(tinylora_model, tl_config)

    t0 = time.time()
    tl_randopt.run_sampling(train_data, evaluate_fn)
    timings["tinylora_randopt_sampling"] = time.time() - t0

    tl_density = tl_randopt.compute_solution_density(base_score=base_score)

    k = max(1, int(len(tl_randopt.perturbation_scores) * 0.1))
    top_k = tl_randopt.select_top_k(k=k)

    t0 = time.time()
    ensemble_res = tl_randopt.run_ensemble_evaluation(
        test_data, evaluate_fn, extract_answer_fn,
        top_k, k_values=[1, min(5, k), k],
    )
    timings["tinylora_randopt_ensemble"] = time.time() - t0

    results["tinylora_randopt"] = {
        "v_dim": tinylora_model.get_total_v_dim(),
        "solution_density": tl_density,
        "sigma_stats": {str(k): v for k, v in tl_randopt.sigma_stats.items()},
        "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
        "best_single": top_k[0][2] if top_k else 0,
    }

    tinylora_model.set_v_vector(torch.zeros(tinylora_model.get_total_v_dim()))

    print("\n" + "=" * 50)
    print("Method 2: Full-Weight RandOpt (Neural Thickets baseline)")
    print("=" * 50)

    fw_config = FullWeightRandOptConfig(
        population_size=config.get("population_size", 50),
        sigma_values=config.get("fw_sigma_values", [0.001, 0.002, 0.005]),
        top_k_ratios=config.get("top_k_ratios", [0.05, 0.1]),
        seed=42,
        device=device,
    )
    fw_randopt = FullWeightRandOpt(model, fw_config)

    t0 = time.time()
    fw_randopt.run_sampling(train_data, evaluate_fn)
    timings["fullweight_randopt_sampling"] = time.time() - t0

    fw_density = fw_randopt.compute_solution_density(base_score)

    results["fullweight_randopt"] = {
        "param_count": fw_randopt.param_count,
        "solution_density": fw_density,
        "sigma_stats": {str(k): v for k, v in fw_randopt.sigma_stats.items()},
    }

    print("\n" + "=" * 50)
    print("COMPARISON SUMMARY")
    print("=" * 50)
    print(f"{'Method':<30} {'Params':<15} {'Sol.Density':<15} {'Time(s)':<10}")
    print("-" * 70)
    print(f"{'Base (no adapt)':<30} {'—':<15} {'—':<15} {timings['base']:<10.1f}")
    print(
        f"{'TinyLoRA-RandOpt (ours)':<30} "
        f"{tinylora_model.get_total_v_dim():<15} "
        f"{tl_density:<15.4f} "
        f"{timings['tinylora_randopt_sampling']:<10.1f}"
    )
    print(
        f"{'Full-Weight RandOpt':<30} "
        f"{fw_randopt.param_count:<15,} "
        f"{fw_density:<15.4f} "
        f"{timings['fullweight_randopt_sampling']:<10.1f}"
    )

    results["timings"] = timings
    return results
