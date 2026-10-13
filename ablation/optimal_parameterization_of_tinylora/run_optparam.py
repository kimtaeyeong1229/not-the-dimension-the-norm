
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
import ray
from vllm import SamplingParams

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_THIS))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_SRC = os.path.join(_REPO, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from src.model_configs import TINYLORA_CONFIGS
from src.run_vllm import (
    load_data, format_prompts, score_outputs,
    run_sampling, run_ensemble,
    compute_solution_density, compute_sigma_stats,
    _save_step_result, _check_step_done, _save_results,
)

from ablation.optimal_parameterization_of_tinylora.treatments import (
    TREATMENTS,
    get_treatment,
)
from ablation.optimal_parameterization_of_tinylora.vllm_engine_optparam import (
    launch_engines_optparam,
    init_tinylora_optparam_on_engines,
    get_delta_norms_on_engines,
    cleanup_engines_optparam,
)

def setup_logging(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "experiment.log")

    logger = logging.getLogger("optparam")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger

def parse_args():
    p = argparse.ArgumentParser(
        description="Optimal Parameterization of TinyLoRA — U/V × S × P factorial ablation"
    )

    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)

    p.add_argument("--tl_config", type=str, default="tiny",
                   help="One of TINYLORA_CONFIGS keys (locked to one config).")
    p.add_argument("--rank", type=int, default=2)

    p.add_argument("--population_size", type=int, default=1000)
    p.add_argument("--tl_sigma_values", type=str, default="0.01,0.05,0.1,0.5,1.0",
                   help="Comma-separated v init scales (sweep). "
                        "Default '0.01,0.05,0.1,0.5,1.0' matches main GSM8K experiment.")
    p.add_argument("--top_k_ratios", type=str, default="0.01,0.04,0.05,0.1")

    p.add_argument("--treatments", type=str, default="all",
                   help="'all' or comma-separated treatment ids/names "
                        "(e.g. '1,4,7' or 'O1_baseline,O4_uv_haar').")
    p.add_argument("--seeds", type=str, default="42,1,2",
                   help="Comma-separated master seeds.")

    p.add_argument("--num_engines", type=int, default=1)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", type=str, default="bfloat16")
    p.add_argument("--gpu_memory", type=float, default=0.7)
    p.add_argument("--cuda_devices", type=str, default=None)
    p.add_argument("--max_tokens", type=int, default=None)

    p.add_argument("--output_dir", type=str,
                   default="results/optimal_parameterization_of_tinylora")

    return p.parse_args()

def parse_treatments(spec: str):
    if spec.strip().lower() == "all":
        return list(TREATMENTS)
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(get_treatment(tok))
    return out

def parse_seeds(spec: str):
    return [int(s.strip()) for s in spec.split(",") if s.strip()]

def main():
    args = parse_args()

    treatments = parse_treatments(args.treatments)
    seeds = parse_seeds(args.seeds)
    top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]

    model_short = args.model.split("/")[-1]
    out_dir = os.path.join(args.output_dir, f"{model_short}_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    log = setup_logging(out_dir)

    log.info("=" * 70)
    log.info("Optimal Parameterization of TinyLoRA — U/V × S × P factorial")
    log.info(f"  Model: {args.model}")
    log.info(f"  Dataset: {args.dataset}")
    log.info(f"  Config: {args.tl_config} ({TINYLORA_CONFIGS[args.tl_config]})")
    log.info(f"  Rank: {args.rank}, σ_v: {args.tl_sigma_values}")
    log.info(f"  Population: {args.population_size}")
    log.info(f"  Treatments ({len(treatments)}): "
             f"{[(t.id, t.name) for t in treatments]}")
    log.info(f"  Seeds ({len(seeds)}): {seeds}")
    log.info(f"  Engines: {args.num_engines}, TP: {args.tp}")
    log.info(f"  GPU memory: {args.gpu_memory}")
    log.info(f"  Output: {out_dir}")
    log.info("=" * 70)

    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    from data_handlers import get_dataset_handler
    handler = get_dataset_handler(args.dataset)
    log.info(f"Handler: {handler.name}, max_tokens={handler.default_max_tokens}")

    train_data, test_data = load_data(
        args.dataset, args.train_samples, args.test_samples
    )

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_prompts = format_prompts(train_data, tokenizer=tokenizer)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    log.info(f"Data: train={len(train_data)}, test={len(test_data)}")

    engines = launch_engines_optparam(
        args.num_engines, args.model, args.precision,
        args.tp, args.gpu_memory, args.cuda_devices,
    )

    max_tokens = args.max_tokens if args.max_tokens else handler.default_max_tokens
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    log.info(f"max_tokens={max_tokens}")

    all_results = {
        "model": args.model,
        "dataset": args.dataset,
        "args": vars(args),
        "start_time": datetime.now().isoformat(),
    }

    base_result = _check_step_done(out_dir, "base_eval")
    if base_result:
        log.info(
            f"[RESUME] Base eval loaded: "
            f"test={base_result['base_test_accuracy']:.4f}"
        )
        base_acc = base_result["base_test_accuracy"]
        base_train_acc = base_result["base_train_accuracy"]
    else:
        log.info("--- Base Model Evaluation ---")
        base_outputs = ray.get(
            engines[0].generate.remote(test_prompts, sampling_params, use_tqdm=False)
        )
        base_acc = score_outputs(base_outputs, test_data, handler=handler)

        base_train_outputs = ray.get(
            engines[0].generate.remote(train_prompts, sampling_params, use_tqdm=False)
        )
        base_train_acc = score_outputs(base_train_outputs, train_data, handler=handler)
        del base_outputs, base_train_outputs

        base_result = {
            "base_test_accuracy": base_acc,
            "base_train_accuracy": base_train_acc,
        }
        _save_step_result(out_dir, "base_eval", base_result)
        log.info(f"Base accuracy: test={base_acc:.4f}, train={base_train_acc:.4f}")

    all_results["base_test_accuracy"] = base_acc
    all_results["base_train_accuracy"] = base_train_acc

    tl_cfg = TINYLORA_CONFIGS[args.tl_config]
    sigma_values = [float(s.strip()) for s in args.tl_sigma_values.split(",") if s.strip()]

    all_results["treatments"] = {}

    for seed in seeds:
        for t in treatments:
            all_results["treatments"].setdefault(t.name, {})

            step_name = f"opt_{t.id:02d}_{t.name}_seed{seed}"

            existing = _check_step_done(out_dir, step_name)
            if existing:
                log.info(
                    f"[RESUME] {step_name} loaded: "
                    f"δ(0)={existing.get('solution_density_0', '?')}, "
                    f"best={existing.get('best_train_score', '?')}"
                )
                all_results["treatments"][t.name][str(seed)] = existing
                continue

            log.info("=" * 70)
            log.info(
                f"Treatment #{t.id} [{t.name}]  seed={seed}  "
                f"(uv={t.uv_treatment}, S={t.s_treatment}, P={t.p_treatment})"
            )
            log.info("=" * 70)

            tl_info = init_tinylora_optparam_on_engines(
                engines,
                rank=args.rank,
                u=tl_cfg["u"],
                ntie=tl_cfg["ntie"],
                seed=seed,
                treatment_id=t.id,
            )
            log.info(f"  v_dim={tl_info['v_dim']}, modules={tl_info['modules']}")

            try:
                norms = get_delta_norms_on_engines(engines, v_value=1.0)
                log.info(
                    f"  ‖ΔW‖_F (v≡1) over {norms['count']} modules: "
                    f"mean={norms['mean']:.6f} ± {norms['std']:.6f} "
                    f"(min={norms['min']:.6f}, max={norms['max']:.6f})"
                )
            except Exception as e:
                log.warning(f"  ‖ΔW‖_F logging failed: {e}")
                norms = {}

            ray.get([
                e.collective_rpc.remote("reset_to_base_weights", args=())
                for e in engines
            ])

            ckpt_dir = os.path.join(out_dir, "checkpoints", step_name)
            scores = run_sampling(
                engines, train_prompts, train_data, sampling_params,
                args.population_size, sigma_values,
                handler=handler,
                perturb_method="tl",
                seed=seed,
                checkpoint_dir=ckpt_dir,
            )

            sigma_stats = compute_sigma_stats(scores, sigma_values)
            density = compute_solution_density(scores, base_train_acc)
            density_0 = sum(
                1 for s in scores.values() if s >= base_train_acc
            ) / max(len(scores), 1)

            log.info(f"  Solution density δ(0): {density_0:.4f}")
            for sig, st in sorted(sigma_stats.items()):
                log.info(
                    f"    σ_v={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}, "
                    f"max={st['max']:.4f}"
                )

            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            max_k = max(1, int(len(scores) * max(top_k_ratios)))
            top_k = [(s, sig, sc) for (s, sig), sc in sorted_scores[:max_k]]

            k_values = sorted(set(
                [1] + [max(1, int(len(scores) * r)) for r in top_k_ratios]
            ))

            ensemble_res, ensemble_responses = run_ensemble(
                engines, test_prompts, test_data, sampling_params,
                top_k, perturb_method="tl", k_values=k_values,
                handler=handler,
            )

            for k, v in ensemble_res.items():
                log.info(f"    Ensemble K={k}: accuracy={v['accuracy']:.4f}")

            step_result = {
                "treatment_id": t.id,
                "treatment_name": t.name,
                "uv_treatment": t.uv_treatment,
                "s_treatment": t.s_treatment,
                "p_treatment": t.p_treatment,
                "seed": seed,
                "config": tl_cfg,
                "v_dim": tl_info["v_dim"],
                "delta_w_norm_v1": norms,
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
                json.dump({str(k): v for k, v in ensemble_responses.items()}, f)

            all_results["treatments"][t.name][str(seed)] = step_result
            log.info(f"  Step [{step_name}] saved")

            del scores, sorted_scores, top_k, ensemble_responses
            gc.collect()

    all_results["end_time"] = datetime.now().isoformat()
    _save_results(out_dir, all_results)

    log.info("=" * 70)
    log.info("SUMMARY (mean over seeds, ens@K=50, K=100)")
    log.info("=" * 70)
    for t in treatments:
        per_seed = all_results["treatments"].get(t.name, {})
        ens50_vals = []
        ens100_vals = []
        delta_vals = []
        for sd, res in per_seed.items():
            ens = res.get("ensemble_results", {})
            if "50" in ens and "accuracy" in ens["50"]:
                ens50_vals.append(ens["50"]["accuracy"])
            if "100" in ens and "accuracy" in ens["100"]:
                ens100_vals.append(ens["100"]["accuracy"])
            d = res.get("delta_w_norm_v1", {})
            if "mean" in d:
                delta_vals.append(d["mean"])
        ens50 = (
            f"{np.mean(ens50_vals):.4f} ± {np.std(ens50_vals):.4f}"
            if ens50_vals else "—"
        )
        ens100 = (
            f"{np.mean(ens100_vals):.4f} ± {np.std(ens100_vals):.4f}"
            if ens100_vals else "—"
        )
        d_str = f"{np.mean(delta_vals):.5f}" if delta_vals else "—"
        log.info(
            f"  #{t.id:02d} {t.name:<32}  "
            f"ens@50 = {ens50}  ens@100 = {ens100}  "
            f"‖ΔW‖_F (v=1) = {d_str}"
        )

    log.info(f"\nAll results saved to {out_dir}")

    cleanup_engines_optparam(engines)

if __name__ == "__main__":
    main()
