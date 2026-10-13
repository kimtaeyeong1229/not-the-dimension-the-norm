
import argparse
import json
import logging
import os
import sys
from datetime import datetime

import ray
from vllm import SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
for _p in (HERE, SRC, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_existing_pp = os.environ.get("PYTHONPATH", "")
_extra_pp = os.pathsep.join([HERE, SRC, REPO_ROOT])
os.environ["PYTHONPATH"] = (
    _extra_pp + (os.pathsep + _existing_pp if _existing_pp else "")
)

import run_vllm as RV
from vllm_engine import TinyLoRALLM, cleanup_engines
from model_configs import TINYLORA_CONFIGS

log = logging.getLogger("tinylora_randopt")

TINY = TINYLORA_CONFIGS["tiny"]

def parse_args():
    p = argparse.ArgumentParser(description="Ablation 3: Importance of TinyLoRA")
    p.add_argument("--method", required=True, choices=["r1", "r2", "r3", "r4"],
                   help="r1=TinyLoRA tiny | r2=USvVᵀ (no P) | "
                        "r3=v·M·P (full-rank) | r4=v·M (full-rank)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)

    p.add_argument("--population_size", type=int, default=1000)
    p.add_argument("--sigma_values", default="0.01,0.05,0.1,0.5,1.0")
    p.add_argument("--top_k_ratios", default="0.01,0.04,0.05,0.1")

    p.add_argument("--num_engines", type=int, default=1)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", default="bfloat16")
    p.add_argument("--gpu_memory", type=float, default=0.85)
    p.add_argument("--cuda_devices", default=None)
    p.add_argument("--max_tokens", type=int, default=1024)

    p.add_argument("--output_root",
                   default=os.path.join(REPO_ROOT, "results", "importance-of-tinylora"),
                   help="Top of the output tree; <model>_<dataset> is appended below.")
    p.add_argument("--output_subdir", default=None,
                   help="Override default cell name (e.g. smoke_r2_seed42)")
    return p.parse_args()

def launch_engines_ablation(num_engines, model_name, precision, tp,
                            gpu_memory_utilization, cuda_devices):
    if cuda_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    cluster = ray.cluster_resources()
    available_gpus = int(cluster.get("GPU", 0))
    if num_engines > available_gpus and tp == 1:
        gpu_per_engine = available_gpus / num_engines
        log.info(f"Multi-engine on {available_gpus} GPU(s): "
                 f"{num_engines} engines × {gpu_per_engine:.2f} GPU each")
    else:
        gpu_per_engine = tp
        required = num_engines * tp
        if available_gpus < required:
            num_engines = available_gpus // tp
            log.warning(f"Reducing num_engines to {num_engines} "
                        f"(only {available_gpus} GPUs)")

    if num_engines == 0:
        raise RuntimeError(f"No GPUs available (need at least {tp})")

    log.info(f"Launching {num_engines} engines (AblationWorkerExtension) for {model_name}…")
    worker_ext = "ablation_worker_extn.AblationWorkerExtension"

    engines = []
    for i in range(num_engines):
        engine_kwargs = dict(
            model=model_name,
            tensor_parallel_size=tp,
            worker_extension_cls=worker_ext,
            dtype=precision,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            disable_log_stats=True,
        )
        if tp > 1:
            engine_kwargs["distributed_executor_backend"] = "ray"
        engine = ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(**engine_kwargs)
        engines.append(engine)
        log.info(f"  Engine {i} created")

    ray.get([e.collective_rpc.remote("store_base_weights", args=()) for e in engines])
    log.info(f"All {num_engines} engines ready")
    return engines

def main():
    args = parse_args()
    sigma_values = [float(s) for s in args.sigma_values.split(",")]
    top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]

    method = args.method
    method_label = method.upper()
    out_name = args.output_subdir or f"{method_label}_seed{args.seed}"
    model_short = args.model.split("/")[-1]
    out_dir = os.path.join(args.output_root,
                           f"{model_short}_{args.dataset}", out_name)
    os.makedirs(out_dir, exist_ok=True)

    logger = RV.setup_logging(out_dir)
    global log
    log = logger

    log.info("=" * 60)
    log.info(f"Ablation 3 (Importance of TinyLoRA) — {method_label} seed={args.seed}")
    log.info(f"  Model: {args.model}")
    log.info(f"  Dataset: {args.dataset} (train {args.train_samples} / "
             f"test {args.test_samples or 'all'})")
    log.info(f"  N = {args.population_size}, σ = {sigma_values}")
    log.info(f"  top_k_ratios = {top_k_ratios}")
    log.info(f"  vLLM: engines={args.num_engines}, tp={args.tp}, "
             f"gpu_mem={args.gpu_memory}, precision={args.precision}")
    log.info(f"  max_tokens = {args.max_tokens}")
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)

    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    from data_handlers import get_dataset_handler
    handler = get_dataset_handler(args.dataset)
    log.info(f"Handler: {handler.name}, default_max_tokens={handler.default_max_tokens}")

    train_data, test_data = RV.load_data(args.dataset, args.train_samples, args.test_samples)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_prompts = RV.format_prompts(train_data, tokenizer=tokenizer)
    test_prompts = RV.format_prompts(test_data, tokenizer=tokenizer)
    log.info(f"Data: train={len(train_data)}, test={len(test_data)}")

    engines = launch_engines_ablation(
        args.num_engines, args.model, args.precision,
        args.tp, args.gpu_memory, args.cuda_devices,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    base_result = RV._check_step_done(out_dir, "base_eval")
    if base_result:
        base_acc = base_result["base_test_accuracy"]
        base_train_acc = base_result["base_train_accuracy"]
        log.info(f"[RESUME] base eval: test={base_acc:.4f}, train={base_train_acc:.4f}")
    else:
        log.info("--- Base Model Evaluation ---")
        base_outputs = ray.get(
            engines[0].generate.remote(test_prompts, sampling_params, use_tqdm=False))
        base_acc = RV.score_outputs(base_outputs, test_data, handler=handler)
        base_train_outputs = ray.get(
            engines[0].generate.remote(train_prompts, sampling_params, use_tqdm=False))
        base_train_acc = RV.score_outputs(base_train_outputs, train_data, handler=handler)
        del base_outputs, base_train_outputs
        base_result = {
            "base_test_accuracy": base_acc,
            "base_train_accuracy": base_train_acc,
        }
        RV._save_step_result(out_dir, "base_eval", base_result)
        log.info(f"Base accuracy: test={base_acc:.4f}, train={base_train_acc:.4f}")

    step_name = f"{method}_randopt"
    existing = RV._check_step_done(out_dir, step_name)
    if existing:
        log.info(f"[RESUME] {step_name} loaded: "
                 f"δ(0)={existing.get('solution_density_0', '?')}")
        cleanup_engines(engines)
        _print_summary(method_label, args.seed, base_acc, existing)
        return

    if method == "r1":
        log.info(f"=== R1: TinyLoRA tiny  SVD✅ vP✅  (u={TINY['u']}, "
                 f"ntie={TINY['ntie']}, rank={TINY['rank']}) ===")
        rpc_name, rpc_args = "init_tinylora", (
            TINY["rank"], TINY["u"], TINY["ntie"], args.seed, None,
        )
        perturb_method = "tl"
    elif method == "r2":
        log.info(f"=== R2: SVD✅ vP❌  (W' = W + v·U·S·Vᵀ, rank={TINY['rank']}, "
                 f"ntie={TINY['ntie']}) ===")
        rpc_name, rpc_args = "init_r2", (
            TINY["rank"], TINY["ntie"], args.seed, None,
        )
        perturb_method = "r2"
    elif method == "r3":
        log.info(f"=== R3: SVD❌ vP✅  (W' = W + v·M·P, full-rank, "
                 f"ntie={TINY['ntie']}) ===")
        rpc_name, rpc_args = "init_r3", (TINY["ntie"], args.seed, None)
        perturb_method = "r3"
    elif method == "r4":
        log.info(f"=== R4: SVD❌ vP❌  (W' = W + v·M, full-rank, "
                 f"ntie={TINY['ntie']}) ===")
        rpc_name, rpc_args = "init_r4", (TINY["ntie"], args.seed, None)
        perturb_method = "r4"
    else:
        raise ValueError(f"unknown method: {method}")

    results = ray.get([
        e.collective_rpc.remote(rpc_name, args=rpc_args) for e in engines
    ])
    init_info = results[0][0] if isinstance(results[0], list) else results[0]
    log.info(f"  init: v_dim={init_info['v_dim']}, "
             f"v_groups={init_info['v_groups']}, modules={init_info['modules']}")

    ckpt_dir = os.path.join(out_dir, "checkpoints", step_name)
    scores = RV.run_sampling(
        engines, train_prompts, train_data, sampling_params,
        args.population_size, sigma_values,
        handler=handler, perturb_method=perturb_method,
        seed=args.seed, checkpoint_dir=ckpt_dir,
    )

    sigma_stats = RV.compute_sigma_stats(scores, sigma_values)
    density = RV.compute_solution_density(scores, base_train_acc)
    density_0 = (
        sum(1 for s in scores.values() if s >= base_train_acc) / len(scores)
        if scores else 0.0
    )
    log.info(f"  Solution density δ(0): {density_0:.4f}")
    for sig, st in sorted(sigma_stats.items()):
        log.info(f"    σ={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}, "
                 f"max={st['max']:.4f}")

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    max_k = max(1, int(len(scores) * max(top_k_ratios)))
    top_k = [(s, sig, sc) for (s, sig), sc in sorted_scores[:max_k]]

    k_values = sorted(set([1] + [max(1, int(len(scores) * r)) for r in top_k_ratios]))

    ensemble_res, ensemble_responses = RV.run_ensemble(
        engines, test_prompts, test_data, sampling_params,
        top_k, perturb_method=perturb_method, k_values=k_values,
        handler=handler,
    )
    for k, v in ensemble_res.items():
        log.info(f"    Ensemble K={k}: accuracy={v['accuracy']:.4f}")

    _RANK_BY_METHOD = {"r1": TINY["rank"], "r2": TINY["rank"], "r3": None, "r4": None}
    _XFORM_BY_METHOD = {
        "r1": "USVt_with_vP_mixing",
        "r2": "USVt_no_P",
        "r3": "M_random_gaussian_with_P",
        "r4": "M_random_gaussian_full_rank",
    }
    step_result = {
        "method": method_label,
        "seed": args.seed,
        "config": {
            "u": TINY["u"], "ntie": TINY["ntie"],
            "rank": _RANK_BY_METHOD[method],
            "transform": _XFORM_BY_METHOD[method],
        },
        "v_dim": init_info["v_dim"],
        "v_groups": init_info["v_groups"],
        "modules": init_info["modules"],
        "sigma_stats": {str(k): v for k, v in sigma_stats.items()},
        "solution_density": {str(m): d for m, d in density.items()},
        "solution_density_0": density_0,
        "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
        "best_train_score": top_k[0][2] if top_k else 0,
        "top_k": [{"seed": int(s), "sigma": float(sig), "score": float(sc)}
                  for s, sig, sc in top_k[:100]],
        "all_scores": [{"seed": int(s), "sigma": float(sig), "score": float(sc)}
                       for (s, sig), sc in scores.items()],
    }
    RV._save_step_result(out_dir, step_name, step_result)

    if ensemble_responses:
        responses_path = os.path.join(out_dir, "responses", f"{step_name}_responses.json")
        os.makedirs(os.path.dirname(responses_path), exist_ok=True)
        with open(responses_path, "w") as f:
            json.dump({str(k): v for k, v in ensemble_responses.items()}, f)

    all_results = {
        "ablation": "importance-of-tinylora",
        "method": method_label,
        "seed": args.seed,
        "model": args.model,
        "dataset": args.dataset,
        "args": vars(args),
        "base_test_accuracy": base_acc,
        "base_train_accuracy": base_train_acc,
        step_name: step_result,
        "end_time": datetime.now().isoformat(),
    }
    RV._save_results(out_dir, all_results)

    _print_summary(method_label, args.seed, base_acc, step_result)
    cleanup_engines(engines)

def _print_summary(method_label, seed, base_acc, step):
    log.info(f"\n{'=' * 60}")
    log.info("DONE")
    log.info(f"{'=' * 60}")
    log.info(f"Method: {method_label}  seed={seed}")
    log.info(f"Base test acc: {base_acc:.4f}")
    log.info(f"δ(0) = {step.get('solution_density_0'):.4f}")
    ens = step.get("ensemble_results", {})
    if ens:
        best_k, best_v = max(ens.items(), key=lambda kv: kv[1]["accuracy"])
        log.info(f"Best ensemble K={best_k}: accuracy={best_v['accuracy']:.4f}")

if __name__ == "__main__":
    main()
