
import json
import os
from collections import Counter

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not found; plotting disabled.")

def load_results(results_dir: str) -> dict:
    results_path = os.path.join(results_dir, "full_results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            return json.load(f)

    results_path = os.path.join(results_dir, "results.json")
    with open(results_path) as f:
        return json.load(f)

def plot_solution_density(density_data: dict, title: str = "", save_path: str = None):
    if not HAS_MPL:
        return

    margins = sorted([float(m) for m in density_data.keys()])
    densities = [density_data[str(m)] if str(m) in density_data else density_data[m]
                 for m in margins]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(margins, densities, "b-o", linewidth=2, markersize=4)
    ax.set_xlabel("Improvement Margin (m)", fontsize=12)
    ax.set_ylabel("Solution Density δ(m)", fontsize=12)
    ax.set_title(title or "Solution Density in TinyLoRA Subspace", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close(fig)

def plot_sigma_comparison(sigma_stats: dict, title: str = "", save_path: str = None):
    if not HAS_MPL:
        return

    sigmas = sorted([float(s) for s in sigma_stats.keys()])
    means = [sigma_stats[str(s)]["mean"] for s in sigmas]
    stds = [sigma_stats[str(s)]["std"] for s in sigmas]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.errorbar(sigmas, means, yerr=stds, fmt="ro-", capsize=5, linewidth=2)
    ax.set_xlabel("Noise Scale (σ)", fontsize=12)
    ax.set_ylabel("Mean Score", fontsize=12)
    ax.set_title(title or "Performance vs. Noise Scale", fontsize=14)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close(fig)

def plot_ensemble_scaling(ensemble_results: dict, title: str = "", save_path: str = None):
    if not HAS_MPL:
        return

    k_values = sorted([int(k) for k in ensemble_results.keys()])
    accuracies = [ensemble_results[str(k)]["accuracy"] for k in k_values]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(k_values, accuracies, "g-s", linewidth=2, markersize=8)
    ax.set_xlabel("Ensemble Size (K)", fontsize=12)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title(title or "Ensemble Accuracy Scaling", fontsize=14)
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.close(fig)

def compute_spectral_discordance(task_scores: dict) -> float:
    tasks = list(task_scores.keys())
    M = len(tasks)
    if M < 2:
        return 0.0

    score_matrix = np.array([task_scores[t] for t in tasks])

    corr_sum = 0.0
    count = 0
    for j in range(M):
        for k in range(j + 1, M):
            if np.std(score_matrix[j]) > 0 and np.std(score_matrix[k]) > 0:
                c = np.corrcoef(score_matrix[j], score_matrix[k])[0, 1]
                corr_sum += c
                count += 1

    if count == 0:
        return 0.0

    mean_corr = corr_sum / count
    discordance = 1.0 - mean_corr
    return float(discordance)

def generate_full_report(results_dir: str):
    results = load_results(results_dir)

    report = []
    report.append("=" * 60)
    report.append("TinyLoRA-RandOpt Experiment Report")
    report.append("=" * 60)

    if "args" in results:
        args = results["args"]
        report.append(f"\nModel: {args.get('model_name', 'N/A')}")
        report.append(f"Dataset: {args.get('dataset', 'N/A')}")
        report.append(f"TinyLoRA u={args.get('u', '?')}, ntie={args.get('ntie', '?')}")
        report.append(f"Population: {args.get('population_size', '?')}")

    if "base_accuracy" in results:
        report.append(f"\nBase accuracy: {results['base_accuracy']:.4f}")

    if "solution_density" in results:
        report.append("\nSolution Density:")
        for m, d in sorted(results["solution_density"].items(), key=lambda x: float(x[0])):
            if float(d) > 0:
                report.append(f"  δ(m={float(m):.4f}) = {float(d):.4f}")

    if "ensemble_results" in results:
        report.append("\nEnsemble Results:")
        for k, v in sorted(results["ensemble_results"].items(), key=lambda x: int(x[0])):
            acc = v["accuracy"] if isinstance(v, dict) else v
            report.append(f"  K={k}: accuracy={acc:.4f}")

    report_text = "\n".join(report)
    print(report_text)

    report_path = os.path.join(results_dir, "report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    if HAS_MPL:
        plots_dir = os.path.join(results_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

        if "solution_density" in results:
            plot_solution_density(
                results["solution_density"],
                save_path=os.path.join(plots_dir, "solution_density.png"),
            )

        if "config" in results and "sigma_stats" in results.get("config", results):
            stats = results.get("sigma_stats", results.get("config", {}).get("sigma_stats", {}))
            if stats:
                plot_sigma_comparison(
                    stats,
                    save_path=os.path.join(plots_dir, "sigma_comparison.png"),
                )

        if "ensemble_results" in results:
            plot_ensemble_scaling(
                results["ensemble_results"],
                save_path=os.path.join(plots_dir, "ensemble_scaling.png"),
            )

    return report_text

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        generate_full_report(sys.argv[1])
    else:
        print("Usage: python analysis.py <results_dir>")
