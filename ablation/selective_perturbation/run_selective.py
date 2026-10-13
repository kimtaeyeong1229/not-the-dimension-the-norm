from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import ray
from vllm import SamplingParams

THIS_FILE = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(THIS_FILE)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.run_vllm import (
    setup_logging,
    load_data,
    format_prompts,
    score_outputs,
    run_sampling,
    run_ensemble,
    compute_solution_density,
    compute_sigma_stats,
    _save_step_result,
    _check_step_done,
    _save_results,
)
from src.vllm_engine import cleanup_engines

from ablation.selective_perturbation.selective_engine import (
    launch_selective_engines,
    init_selective_tinylora_on_engines,
)
from ablation.selective_perturbation.selective_configs import (
    CELLS,
    DEFAULTS,
)

def parse_args():
    p = argparse.ArgumentParser(
        description="Selective Perturbation Ablation runner"
    )
    p.add_argument("--cell", type=str, required=True, choices=list(CELLS.keys()))
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--model", type=str, default=DEFAULTS["model"])
    p.add_argument("--dataset", type=str, default=DEFAULTS["dataset"])
    p.add_argument("--train_samples", type=int, default=DEFAULTS["train_samples"])
    p.add_argument("--test_samples", type=int, default=DEFAULTS["test_samples"])
    p.add_argument("--rank", type=int, default=DEFAULTS["rank"])
    p.add_argument("--u", type=int, default=DEFAULTS["u"])
    p.add_argument("--ntie", type=int, default=DEFAULTS["ntie"])
    p.add_argument(
        "--population_size", type=int, default=DEFAULTS["population_size"]
    )
    p.add_argument(
        "--tl_sigma_values", type=str,
        default=",".join(str(s) for s in DEFAULTS["tl_sigma_values"]),
    )
    p.add_argument(
        "--top_k_ratios", type=str,
        default=",".join(str(r) for r in DEFAULTS["top_k_ratios"]),
    )
    p.add_argument("--max_tokens", type=int, default=DEFAULTS["max_tokens"])

    p.add_argument("--num_engines", type=int, default=DEFAULTS["num_engines"])
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", type=str, default=DEFAULTS["precision"])
    p.add_argument("--gpu_memory", type=float, default=DEFAULTS["gpu_memory"])
    p.add_argument("--cuda_devices", type=str, default=None)

    p.add_argument(
        "--output_dir", type=str,
        default="results/selective_perturbation",
    )

    return p.parse_args()

def main():
    args = parse_args()
    cell = CELLS[args.cell]

    tl_sigma_values = [float(s) for s in args.tl_sigma_values.split(",")]
    top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]

    model_short = args.model.split("/")[-1]
    out_dir = os.path.join(
        args.output_dir,
        f"{model_short}_{args.dataset}",
        f"{args.cell}_seed{args.seed}",
    )
    os.makedirs(out_dir, exist_ok=True)

    log = setup_logging(out_dir)
    log.info("=" * 60)
    log.info(f"Selective Perturbation Ablation — {args.cell}")
    log.info(f"  Model       : {args.model}")
    log.info(f"  Dataset     : {args.dataset}")
    log.info(
        f"  Cell {args.cell}     : layer_group={cell['layer_group']}, "
        f"module_kind={cell['module_kind']}, "
        f"layer_range={cell['layer_range']}, "
        f"target_modules={cell['target_modules']}, "
        f"expected_v_dim={cell['expected_v_dim']}"
    )
    log.info(f"  Seed (RandOpt): {args.seed}")
    log.info(
        f"  TinyLoRA cfg : u={args.u}, ntie={args.ntie}, rank={args.rank}"
    )
    log.info(
        f"  RandOpt      : N={args.population_size}, "
        f"sigmas={tl_sigma_values}, top_k_ratios={top_k_ratios}"
    )
    log.info(
        f"  vLLM         : num_engines={args.num_engines}, tp={args.tp}, "
        f"gpu_memory={args.gpu_memory}, precision={args.precision}"
    )
    log.info(f"  max_tokens   : {args.max_tokens}")
    log.info(f"  Output       : {out_dir}")
    log.info("=" * 60)

    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump({"args": vars(args), "cell": cell}, f, indent=2)

    from data_handlers import get_dataset_handler
    from transformers import AutoTokenizer

    handler = get_dataset_handler(args.dataset)
    log.info(f"Handler: {handler.name}, default_max_tokens={handler.default_max_tokens}")

    train_data, test_data = load_data(
        args.dataset, args.train_samples, args.test_samples
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_prompts = format_prompts(train_data, tokenizer=tokenizer)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    log.info(f"Data: train={len(train_data)}, test={len(test_data)}")

    engines = launch_selective_engines(
        args.num_engines,
        args.model,
        args.precision,
        args.tp,
        args.gpu_memory,
        args.cuda_devices,
    )

    max_tokens = args.max_tokens or handler.default_max_tokens
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    log.info(f"SamplingParams: temperature=0.0, max_tokens={max_tokens}")

    all_results = {
        "ablation": "selective_perturbation",
        "model": args.model,
        "dataset": args.dataset,
        "cell_id": args.cell,
        "cell": cell,
        "args": vars(args),
        "start_time": datetime.now().isoformat(),
    }

    base_result = _check_step_done(out_dir, "base_eval")
    if base_result:
        log.info(
            f"[RESUME] base_eval: test={base_result['base_test_accuracy']:.4f}, "
            f"train={base_result['base_train_accuracy']:.4f}"
        )
        base_acc = base_result["base_test_accuracy"]
        base_train_acc = base_result["base_train_accuracy"]
    else:
        log.info("--- Base Model Evaluation ---")
        base_outputs = ray.get(
            engines[0].generate.remote(
                test_prompts, sampling_params, use_tqdm=False
            )
        )
        base_acc = score_outputs(base_outputs, test_data, handler=handler)

        base_train_outputs = ray.get(
            engines[0].generate.remote(
                train_prompts, sampling_params, use_tqdm=False
            )
        )
        base_train_acc = score_outputs(
            base_train_outputs, train_data, handler=handler
        )
        del base_outputs, base_train_outputs

        base_result = {
            "base_test_accuracy": base_acc,
            "base_train_accuracy": base_train_acc,
        }
        _save_step_result(out_dir, "base_eval", base_result)
        log.info(
            f"Base accuracy: test={base_acc:.4f}, train={base_train_acc:.4f}"
        )

    all_results["base_test_accuracy"] = base_acc
    all_results["base_train_accuracy"] = base_train_acc

    step_name = f"selective_{args.cell}_seed{args.seed}"
    existing = _check_step_done(out_dir, step_name)
    if existing:
        log.info(
            f"[RESUME] {step_name}: "
            f"v_dim={existing.get('v_dim')}, "
            f"δ(0)={existing.get('solution_density_0')}"
        )
        all_results["selective_randopt"] = existing
    else:
        log.info("=" * 60)
        log.info(
            f"Init selective TinyLoRA: layer_range={cell['layer_range']}, "
            f"target_modules={cell['target_modules']}"
        )
        log.info("=" * 60)

        tl_info = init_selective_tinylora_on_engines(
            engines,
            rank=args.rank,
            u=args.u,
            ntie=args.ntie,
            seed=args.seed,
            target_modules=cell["target_modules"],
            layer_range=cell["layer_range"],
        )
        log.info(
            f"  v_dim={tl_info['v_dim']}, v_groups={tl_info['v_groups']}, "
            f"modules={tl_info['modules']}"
        )
        log.info(f"  v_group_keys={tl_info.get('v_group_keys')}")
        log.info(f"  module_names_sample={tl_info.get('module_names_sample')}")
        if tl_info["v_dim"] != cell["expected_v_dim"]:
            log.warning(
                f"v_dim={tl_info['v_dim']} differs from expected "
                f"{cell['expected_v_dim']} — check fused-weight assumptions"
            )
        else:
            log.info(
                f"  v_dim matches expected ({cell['expected_v_dim']}) ✓"
            )

        ckpt_dir = os.path.join(out_dir, "checkpoints", step_name)
        scores = run_sampling(
            engines,
            train_prompts,
            train_data,
            sampling_params,
            args.population_size,
            tl_sigma_values,
            handler=handler,
            perturb_method="tl",
            seed=args.seed,
            checkpoint_dir=ckpt_dir,
        )

        sigma_stats = compute_sigma_stats(scores, tl_sigma_values)
        density = compute_solution_density(scores, base_train_acc)
        density_0 = (
            sum(1 for s in scores.values() if s >= base_train_acc)
            / len(scores)
        )
        log.info(f"  Solution density δ(0): {density_0:.4f}")
        for sig, st in sorted(sigma_stats.items()):
            log.info(
                f"    σ={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}, "
                f"max={st['max']:.4f}"
            )

        sorted_scores = sorted(
            scores.items(), key=lambda x: x[1], reverse=True
        )
        max_k = max(1, int(len(scores) * max(top_k_ratios)))
        top_k = [(s, sig, sc) for (s, sig), sc in sorted_scores[:max_k]]

        k_values = sorted(set(
            [1] + [max(1, int(len(scores) * r)) for r in top_k_ratios]
        ))

        ensemble_res, ensemble_responses = run_ensemble(
            engines,
            test_prompts,
            test_data,
            sampling_params,
            top_k,
            perturb_method="tl",
            k_values=k_values,
            handler=handler,
        )
        for k, v in ensemble_res.items():
            log.info(f"    Ensemble K={k}: accuracy={v['accuracy']:.4f}")

        step_result = {
            "cell_id": args.cell,
            "cell": cell,
            "v_dim": tl_info["v_dim"],
            "v_groups": tl_info["v_groups"],
            "n_modules": tl_info["modules"],
            "v_group_keys": tl_info.get("v_group_keys"),
            "module_names_sample": tl_info.get("module_names_sample"),
            "tinylora_config": {
                "u": args.u, "ntie": args.ntie, "rank": args.rank,
            },
            "randopt_seed": args.seed,
            "sigma_stats": {str(k): v for k, v in sigma_stats.items()},
            "solution_density": {str(m): d for m, d in density.items()},
            "solution_density_0": density_0,
            "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
            "best_train_score": top_k[0][2] if top_k else 0,
            "top_k": [
                {"seed": int(s), "sigma": float(sig), "score": float(sc)}
                for s, sig, sc in top_k[:100]
            ],
            "all_scores": [
                {"seed": int(s), "sigma": float(sig), "score": float(sc)}
                for (s, sig), sc in scores.items()
            ],
        }
        _save_step_result(out_dir, step_name, step_result)

        responses_path = os.path.join(
            out_dir, "responses", f"{step_name}_responses.json"
        )
        os.makedirs(os.path.dirname(responses_path), exist_ok=True)
        with open(responses_path, "w") as f:
            json.dump(
                {str(k): v for k, v in ensemble_responses.items()}, f
            )

        all_results["selective_randopt"] = step_result
        log.info(f"Step [{step_name}] saved → {out_dir}/steps/{step_name}.json")

    all_results["end_time"] = datetime.now().isoformat()
    _save_results(out_dir, all_results)

    log.info("=" * 60)
    log.info("DONE")
    log.info(f"  Cell {args.cell} / seed {args.seed}")
    log.info(f"  Base test acc: {base_acc:.4f}")
    sr = all_results.get("selective_randopt", {})
    ens = sr.get("ensemble_results", {})
    if ens:
        best_k, best_v = max(ens.items(), key=lambda x: x[1]["accuracy"])
        log.info(
            f"  Best ensemble: K={best_k}, accuracy={best_v['accuracy']:.4f}"
        )
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)

    cleanup_engines(engines)

if __name__ == "__main__":
    main()
