
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import torch
import numpy as np
from tqdm import tqdm

@dataclass
class RandOptConfig:
    population_size: int = 100
    sigma_values: list = field(default_factory=lambda: [0.01, 0.05, 0.1, 0.5, 1.0])
    top_k_ratios: list = field(default_factory=lambda: [0.01, 0.05, 0.1])
    v0: Optional[torch.Tensor] = None
    seed: int = 42
    device: str = "cpu"

class TinyLoRARandOpt:

    def __init__(self, tinylora_model, config: RandOptConfig):
        self.model = tinylora_model
        self.config = config
        self.v_dim = tinylora_model.get_total_v_dim()
        self.v0 = config.v0 if config.v0 is not None else torch.zeros(self.v_dim)
        self.rng = np.random.default_rng(config.seed)

        self.perturbation_scores = {}
        self.sigma_stats = {}

    def generate_perturbation(self, seed: int, sigma: float) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        epsilon = torch.randn(self.v_dim, generator=gen)
        return self.v0 + sigma * epsilon

    def apply_perturbation(self, seed: int, sigma: float):
        v_perturbed = self.generate_perturbation(seed, sigma)
        self.model.set_v_vector(v_perturbed)

    def restore_base(self):
        self.model.set_v_vector(self.v0.clone())

    def evaluate_fn_default(self, model, eval_data):
        raise NotImplementedError(
            "Provide an evaluate_fn to run_sampling(). "
            "It should take (model, eval_data) and return a float score."
        )

    def run_sampling(self, eval_data, evaluate_fn, verbose=True):
        seeds = self.rng.choice(
            2**31, size=self.config.population_size, replace=False
        ).tolist()

        total_evals = len(seeds) * len(self.config.sigma_values)
        if verbose:
            print(f"TinyLoRA-RandOpt Sampling")
            print(f"  v_dim={self.v_dim}, population={self.config.population_size}")
            print(f"  sigmas={self.config.sigma_values}")
            print(f"  Total evaluations: {total_evals}")

        self.perturbation_scores = {}

        iterator = tqdm(
            [(s, sig) for s in seeds for sig in self.config.sigma_values],
            desc="Sampling",
            disable=not verbose,
        )

        for seed_val, sigma in iterator:
            self.apply_perturbation(seed_val, sigma)
            score = evaluate_fn(self.model, eval_data)
            self.perturbation_scores[(seed_val, sigma)] = score
            iterator.set_postfix({"score": f"{score:.4f}", "σ": sigma})

        self.restore_base()

        self._compute_sigma_stats(verbose)

        return self.perturbation_scores

    def _compute_sigma_stats(self, verbose=True):
        self.sigma_stats = {}
        for sigma in self.config.sigma_values:
            scores = [
                s for (_, sig), s in self.perturbation_scores.items()
                if sig == sigma
            ]
            if scores:
                self.sigma_stats[sigma] = {
                    "mean": np.mean(scores),
                    "std": np.std(scores),
                    "max": np.max(scores),
                    "min": np.min(scores),
                    "count": len(scores),
                }

        if verbose:
            print("\nPer-sigma statistics:")
            for sigma, stats in sorted(self.sigma_stats.items()):
                print(
                    f"  σ={sigma:.4f}: mean={stats['mean']:.4f} "
                    f"±{stats['std']:.4f}, max={stats['max']:.4f}"
                )

    def select_top_k(self, k: int = None, ratio: float = None):
        if k is None:
            if ratio is None:
                ratio = self.config.top_k_ratios[0]
            k = max(1, int(len(self.perturbation_scores) * ratio))

        sorted_perturbs = sorted(
            self.perturbation_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        top_k = [
            (seed, sigma, score)
            for (seed, sigma), score in sorted_perturbs[:k]
        ]

        return top_k

    def run_ensemble_evaluation(
        self,
        test_data,
        evaluate_fn,
        extract_answer_fn,
        top_k_list,
        k_values=None,
        verbose=True,
    ):
        if k_values is None:
            k_values = [1, 5, 10, min(50, len(top_k_list))]
            k_values = [k for k in k_values if k <= len(top_k_list)]

        max_k = max(k_values)
        top_k_subset = top_k_list[:max_k]

        all_answers = []
        for idx, (seed_val, sigma, _) in enumerate(
            tqdm(top_k_subset, desc="Ensemble eval", disable=not verbose)
        ):
            self.apply_perturbation(seed_val, sigma)
            answers = []
            for sample in test_data:
                ans = extract_answer_fn(self.model, sample)
                answers.append(ans)
            all_answers.append(answers)

        self.restore_base()

        results = {}
        for k in k_values:
            correct = 0
            total = len(test_data)
            for sample_idx in range(total):
                votes = [all_answers[p][sample_idx] for p in range(k)]
                votes = [v for v in votes if v is not None and v != ""]
                if votes:
                    majority = Counter(votes).most_common(1)[0][0]
                else:
                    majority = ""

                ground_truth = test_data[sample_idx].get(
                    "answer", test_data[sample_idx].get("ground_truth", "")
                )
                if str(majority).strip() == str(ground_truth).strip():
                    correct += 1

            accuracy = correct / total if total > 0 else 0.0
            results[k] = {
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
            }
            if verbose:
                print(f"  K={k}: accuracy={accuracy:.4f} ({correct}/{total})")

        return results

    def compute_solution_density(self, margin: float = 0.0, base_score: float = None):
        if base_score is None:
            base_score = 0.0

        improving = sum(
            1 for s in self.perturbation_scores.values()
            if s >= base_score + margin
        )
        total = len(self.perturbation_scores)
        return improving / total if total > 0 else 0.0

    def compute_solution_density_curve(self, base_score: float = 0.0, margins=None):
        if margins is None:
            scores = list(self.perturbation_scores.values())
            max_improvement = max(scores) - base_score if scores else 0
            margins = np.linspace(0, max(0.01, max_improvement), 20)

        return {
            m: self.compute_solution_density(margin=m, base_score=base_score)
            for m in margins
        }

    def save_results(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)

        results = {
            "config": {
                "population_size": self.config.population_size,
                "sigma_values": self.config.sigma_values,
                "top_k_ratios": self.config.top_k_ratios,
                "v_dim": self.v_dim,
                "seed": self.config.seed,
            },
            "sigma_stats": {
                str(k): v for k, v in self.sigma_stats.items()
            },
            "top_perturbations": [
                {"seed": int(s), "sigma": float(sig), "score": float(sc)}
                for s, sig, sc in self.select_top_k(k=min(50, len(self.perturbation_scores)))
            ],
        }

        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {output_dir}")
