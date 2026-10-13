
import json
import os
import time
from typing import Optional

import ray

from run_vllm import (
    run_sampling,
    run_ensemble,
    score_outputs,
    compute_solution_density,
    compute_sigma_stats,
    _save_step_result,
    _check_step_done,
)
from vllm_engine import init_tinylora_on_engines

from configs import SweepConfig, TINYLORA_U, TINYLORA_NTIE

def evaluate_base_train(
    engines,
    train_prompts: list,
    train_data: list,
    sampling_params,
    handler,
    log,
) -> float:
    log.info(f"  [base-train] evaluating {len(train_data)} train samples on engine[0]")
    t0 = time.time()
    outputs = ray.get(
        engines[0].generate.remote(train_prompts, sampling_params, use_tqdm=False)
    )
    acc = score_outputs(outputs, train_data, handler=handler)
    log.info(f"  [base-train] acc={acc:.4f} ({time.time()-t0:.1f}s)")
    return acc

def evaluate_base_test(
    engines,
    test_prompts: list,
    test_data: list,
    sampling_params,
    handler,
    log,
) -> float:
    log.info(f"  [base-test] evaluating {len(test_data)} test samples on engine[0]")
    t0 = time.time()
    outputs = ray.get(
        engines[0].generate.remote(test_prompts, sampling_params, use_tqdm=False)
    )
    acc = score_outputs(outputs, test_data, handler=handler)
    log.info(f"  [base-test] acc={acc:.4f} ({time.time()-t0:.1f}s)")
    return acc

def run_single_config(
    *,
    engines,
    config: SweepConfig,
    seed: int,
    train_data: list,
    train_prompts: list,
    test_data: list,
    test_prompts: list,
    sampling_params,
    handler,
    base_train_acc: float,
    base_test_acc: float,
    out_dir: str,
    log,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    existing = _check_step_done(out_dir, "randopt")
    if existing:
        log.info(
            f"[RESUME] {config.id} seed={seed} step loaded "
            f"(δ(0)={existing.get('solution_density_0', '?')})"
        )
        return existing

    log.info("=" * 70)
    log.info(
        f"[sweep] {config.id} | seed={seed} | rank={config.rank} | "
        f"N={config.population_size} | t.s={config.train_samples} | "
        f"σ={config.sigma_values} | K={config.k_values}"
    )
    log.info("=" * 70)

    tl_info = init_tinylora_on_engines(
        engines,
        rank=config.rank,
        u=TINYLORA_U,
        ntie=TINYLORA_NTIE,
        seed=seed,
    )
    log.info(
        f"  TinyLoRA: rank={config.rank} u={TINYLORA_U} ntie={TINYLORA_NTIE} "
        f"v_dim={tl_info['v_dim']} v_groups={tl_info['v_groups']} "
        f"modules={tl_info['modules']}"
    )

    ckpt_dir = os.path.join(out_dir, "checkpoints", "randopt")
    os.makedirs(ckpt_dir, exist_ok=True)

    scores = run_sampling(
        engines,
        train_prompts,
        train_data,
        sampling_params,
        config.population_size,
        config.sigma_values,
        perturb_method="tl",
        seed=seed,
        checkpoint_dir=ckpt_dir,
        handler=handler,
    )

    sigma_stats = compute_sigma_stats(scores, config.sigma_values)
    density = compute_solution_density(scores, base_train_acc)
    density_0 = (
        sum(1 for s in scores.values() if s >= base_train_acc) / len(scores)
        if scores else 0.0
    )

    log.info(f"  Solution density δ(0) = {density_0:.4f}")
    for sig, st in sorted(sigma_stats.items()):
        log.info(
            f"    σ={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}  "
            f"max={st['max']:.4f}  min={st['min']:.4f}  n={st['count']}"
        )

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    max_k_request = max(config.k_values)
    max_k = min(max_k_request, len(sorted_scores))
    top_k = [(s, sig, sc) for (s, sig), sc in sorted_scores[:max_k]]

    effective_k_values = sorted(set(k for k in config.k_values if k <= max_k))
    if not effective_k_values:
        effective_k_values = [max_k] if max_k > 0 else [1]

    if max_k_request > len(sorted_scores):
        log.info(
            f"  [warn] requested max K={max_k_request} > population "
            f"{len(sorted_scores)}; capped K-list to {effective_k_values}"
        )

    ensemble_res, ensemble_responses = run_ensemble(
        engines,
        test_prompts,
        test_data,
        sampling_params,
        top_k,
        perturb_method="tl",
        k_values=effective_k_values,
        handler=handler,
    )

    for k in sorted(ensemble_res.keys()):
        v = ensemble_res[k]
        log.info(
            f"    Ensemble K={k}: accuracy={v['accuracy']:.4f} "
            f"({v['correct']}/{v['total']})"
        )

    step_result = {
        "sweep_id": config.id,
        "seed": seed,
        "config": {
            "rank": config.rank,
            "u": TINYLORA_U,
            "ntie": TINYLORA_NTIE,
            "population_size": config.population_size,
            "train_samples": config.train_samples,
            "sigma_values": config.sigma_values,
            "k_values": config.k_values,
        },
        "v_dim": tl_info["v_dim"],
        "v_groups": tl_info["v_groups"],
        "modules": tl_info["modules"],
        "base_test_accuracy": base_test_acc,
        "base_train_accuracy": base_train_acc,
        "sigma_stats": {str(k): v for k, v in sigma_stats.items()},
        "solution_density": {str(m): d for m, d in density.items()},
        "solution_density_0": density_0,
        "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
        "best_train_score": top_k[0][2] if top_k else 0.0,
        "top_k": [
            {"seed": int(s), "sigma": float(sig), "score": float(sc)}
            for s, sig, sc in top_k[:max(config.k_values)]
        ],
        "all_scores": [
            {"seed": int(s), "sigma": float(sig), "score": float(sc)}
            for (s, sig), sc in scores.items()
        ],
    }
    _save_step_result(out_dir, "randopt", step_result)

    responses_dir = os.path.join(out_dir, "responses")
    os.makedirs(responses_dir, exist_ok=True)
    with open(os.path.join(responses_dir, "randopt_responses.json"), "w") as f:
        json.dump({str(k): v for k, v in ensemble_responses.items()}, f)

    log.info(f"  saved → {out_dir}/steps/randopt.json")
    return step_result
