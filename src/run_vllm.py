
import argparse
import gc
import json
import logging
import os
import sys
import time
from collections import Counter
from datetime import datetime
from math import ceil

import numpy as np
import ray
from vllm import SamplingParams

def setup_logging(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "experiment.log")

    logger = logging.getLogger("tinylora_randopt")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger

log = logging.getLogger("tinylora_randopt")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_configs import MODELS, TINYLORA_CONFIGS, BENCHMARKS
from vllm_engine import launch_engines, init_tinylora_on_engines, cleanup_engines

def parse_args():
    p = argparse.ArgumentParser(description="TinyLoRA-RandOpt with vLLM")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)

    p.add_argument("--tl_configs", type=str, default="tiny",
                   help="Comma-separated TinyLoRA configs to sweep")
    p.add_argument("--rank", type=int, default=2)

    p.add_argument("--population_size", type=int, default=1000)
    p.add_argument("--tl_sigma_values", type=str, default="0.01,0.05,0.1,0.5,1.0")
    p.add_argument("--fw_sigma_values", type=str, default="0.001,0.002,0.005")
    p.add_argument("--top_k_ratios", type=str, default="0.01,0.02,0.05,0.1")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num_engines", type=int, default=4)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", type=str, default="bfloat16")
    p.add_argument("--gpu_memory", type=float, default=0.85)
    p.add_argument("--cuda_devices", type=str, default=None)
    p.add_argument("--max_tokens", type=int, default=None,
                   help="Override default max_tokens for dataset")
    p.add_argument("--max_model_len", type=int, default=None,
                   help="Override model's default max context length for vLLM KV cache")

    p.add_argument("--compare_fw", action="store_true",
                   help="Also run Full-Weight RandOpt baseline")

    p.add_argument("--output_dir", type=str, default="results")

    return p.parse_args()

BENCHMARK_PATHS = {
    "gsm8k": ("data/gsm8k/train.parquet", "data/gsm8k/test.parquet"),
    "math500": ("data/math-500/test.jsonl", "data/math-500/test.jsonl"),
    "olympiadbench": ("data/olympiadbench/OE_TO_maths_en_COMP.parquet", "data/olympiadbench/OE_TO_maths_en_COMP.parquet"),
    "countdown": ("data/countdown/countdown.json", "data/countdown/countdown.json"),
    "mbpp": ("data/mbpp_full", "data/mbpp_full"),
    "rocstories": ("data/rocstories/train.parquet", "data/rocstories/test.parquet"),
    "uspto50k": ("data/uspto_50k/train.parquet", "data/uspto_50k/test.parquet"),
}

def load_data(dataset: str, train_n: int, test_n: int = None):
    from data_handlers import get_dataset_handler

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    handler = get_dataset_handler(dataset)

    train_path_rel, test_path_rel = BENCHMARK_PATHS[dataset]
    train_path = os.path.join(project_root, train_path_rel)
    test_path = os.path.join(project_root, test_path_rel)

    if train_path == test_path:
        all_data = handler.load_data(train_path, max_samples=None)
        train_data = all_data[:train_n]
        test_data = all_data[train_n:] if test_n is None else all_data[train_n:train_n + test_n]
    else:
        train_data = handler.load_data(train_path, split="train", max_samples=train_n)
        test_data = handler.load_data(test_path, split="test", max_samples=test_n)

    return train_data, test_data

def format_prompts(data: list, tokenizer=None) -> list:
    prompts = []
    for item in data:
        messages = item.get("messages")
        if messages and tokenizer and hasattr(tokenizer, 'apply_chat_template'):
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        elif messages:
            text = messages[-1]["content"]
        else:
            text = f"Solve this math problem step by step. Show your work and put your final answer after ####.\n\nQuestion: {item.get('question', '')}\n\nAnswer:"
        prompts.append(text)
    return prompts

def score_outputs(outputs, data: list, handler=None) -> float:
    if handler is None:
        import re
        correct = 0
        for i, output in enumerate(outputs):
            response = output.outputs[0].text
            matches = re.findall(r"####\s*([\-\d\.\,]+)", response)
            predicted = matches[-1].replace(",", "").strip() if matches else ""
            if not predicted:
                matches = re.findall(r"([\-]?\d[\d\,]*\.?\d*)", response)
                predicted = matches[-1].replace(",", "").strip() if matches else ""
            expected = data[i].get("ground_truth", "")
            try:
                if predicted and float(predicted) == float(expected):
                    correct += 1
            except (ValueError, TypeError):
                if predicted == expected:
                    correct += 1
        return correct / len(data) if data else 0.0

    import numpy as np
    rewards = []
    for output, item in zip(outputs, data):
        response = output.outputs[0].text
        gt = item.get("ground_truth")
        if gt is not None:
            rewards.append(float(handler.compute_reward(response, gt)))
        else:
            rewards.append(0.0)
    return float(np.mean(rewards)) if rewards else 0.0

def run_sampling(
    engines,
    prompts,
    data,
    sampling_params,
    population_size: int,
    sigma_values: list,
    perturb_method: str,
    seed: int = 42,
    checkpoint_dir: str = None,
    handler=None,
):
    num_engines = len(engines)
    rng = np.random.default_rng(seed)

    all_seeds = rng.choice(2**31, size=population_size, replace=False).tolist()
    all_sigmas = [sigma_values[i % len(sigma_values)] for i in range(population_size)]

    perturb_fn = f"{perturb_method}_perturb_weights"
    restore_fn = f"{perturb_method}_restore_weights"

    scores = {}
    start_idx = 0
    if checkpoint_dir:
        ckpt_path = os.path.join(checkpoint_dir, f"sampling_{perturb_method}_checkpoint.json")
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                ckpt = json.load(f)
            scores = {(int(r["seed"]), r["sigma"]): r["score"] for r in ckpt["scores"]}
            start_idx = ckpt.get("next_idx", len(scores))
            print(f"  Resuming from checkpoint: {len(scores)} scores loaded, starting at idx {start_idx}")

    total = len(all_seeds)
    num_batches = ceil((total - start_idx) / num_engines)

    print(f"  Sampling: {total} perturbations ({total - start_idx} remaining), "
          f"{num_batches} batches, {num_engines} engines, method={perturb_method}")

    t0 = time.time()
    for batch_idx in range(num_batches):
        abs_start = start_idx + batch_idx * num_engines
        abs_end = min(abs_start + num_engines, total)
        batch = [(all_seeds[i], all_sigmas[i]) for i in range(abs_start, abs_end)]
        batch_size = len(batch)

        ray.get([
            engines[i].collective_rpc.remote(
                perturb_fn, args=(int(s), sig)
            )
            for i, (s, sig) in enumerate(batch)
        ])

        outputs = ray.get([
            engines[i].generate.remote(prompts, sampling_params, use_tqdm=False)
            for i in range(batch_size)
        ])

        ray.get([
            engines[i].collective_rpc.remote(
                restore_fn, args=(int(s), sig)
            )
            for i, (s, sig) in enumerate(batch)
        ])

        for i, (s, sig) in enumerate(batch):
            score = score_outputs(outputs[i], data, handler=handler)
            scores[(s, sig)] = score

        done = abs_end
        elapsed = time.time() - t0
        rate = (done - start_idx) / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        best = max(scores.values()) if scores else 0
        print(f"    [{done}/{total}] best={best:.4f} rate={rate:.1f}/s ETA={eta:.0f}s",
              end="\r", flush=True)

        if checkpoint_dir and (batch_idx + 1) % 50 == 0:
            _save_sampling_checkpoint(checkpoint_dir, perturb_method, scores, abs_end)

        del outputs
        gc.collect()

    elapsed = time.time() - t0
    print(f"\n  Sampling done: {elapsed:.1f}s, best={max(scores.values()):.4f}")

    if checkpoint_dir:
        _save_sampling_checkpoint(checkpoint_dir, perturb_method, scores, total)

    return scores

def _save_sampling_checkpoint(checkpoint_dir, method, scores, next_idx):
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt = {
        "next_idx": next_idx,
        "total_scores": len(scores),
        "scores": [
            {"seed": int(s), "sigma": float(sig), "score": float(sc)}
            for (s, sig), sc in scores.items()
        ],
    }
    path = os.path.join(checkpoint_dir, f"sampling_{method}_checkpoint.json")
    with open(path, "w") as f:
        json.dump(ckpt, f)
    return path

def run_ensemble(
    engines,
    prompts,
    data,
    sampling_params,
    top_k_list,
    perturb_method: str,
    k_values: list = None,
    handler=None,
):
    if k_values is None:
        k_values = [1, 5, 10, min(50, len(top_k_list))]
        k_values = sorted(set(k for k in k_values if k <= len(top_k_list)))

    max_k = max(k_values)
    top_k_subset = top_k_list[:max_k]
    num_engines = len(engines)
    num_samples = len(data)

    perturb_fn = f"{perturb_method}_perturb_weights"
    restore_fn = f"{perturb_method}_restore_weights"

    extract_extra_params = set()
    if handler and hasattr(handler, 'extract_answer_for_voting'):
        import inspect
        extract_extra_params = set(
            inspect.signature(handler.extract_answer_for_voting).parameters
        )

    all_answers = {}
    all_responses = {}

    num_batches = ceil(max_k / num_engines)
    print(f"  Ensemble: {max_k} models, {num_batches} batches")

    t0 = time.time()
    for batch_idx in range(num_batches):
        start = batch_idx * num_engines
        end = min(start + num_engines, max_k)
        batch = [(top_k_subset[i][0], top_k_subset[i][1]) for i in range(start, end)]
        batch_size = len(batch)

        ray.get([
            engines[i].collective_rpc.remote(perturb_fn, args=(int(s), sig))
            for i, (s, sig) in enumerate(batch)
        ])

        outputs = ray.get([
            engines[i].generate.remote(prompts, sampling_params, use_tqdm=False)
            for i in range(batch_size)
        ])

        ray.get([
            engines[i].collective_rpc.remote(restore_fn, args=(int(s), sig))
            for i, (s, sig) in enumerate(batch)
        ])

        for i in range(batch_size):
            model_idx = start + i
            answers = []
            responses = []
            for j in range(num_samples):
                resp = outputs[i][j].outputs[0].text
                responses.append(resp)
                if handler and hasattr(handler, 'extract_answer_for_voting'):
                    extra_kwargs = {}
                    if 'numbers' in extract_extra_params:
                        extra_kwargs['numbers'] = data[j].get('numbers')
                    result = handler.extract_answer_for_voting(resp, **extra_kwargs)
                    if isinstance(result, tuple):
                        answer = result[0] if result[1] else ""
                    else:
                        answer = result
                elif handler:
                    answer = handler.extract_answer(resp)
                else:
                    import re
                    matches = re.findall(r"####\s*([\-\d\.\,]+)", resp)
                    answer = matches[-1].replace(",", "").strip() if matches else ""
                answers.append(answer)
            all_answers[model_idx] = answers
            all_responses[model_idx] = responses

        del outputs
        gc.collect()

    import numpy as np
    results = {}
    for k in k_values:
        rewards = []
        for sample_idx in range(num_samples):
            votes = [
                all_answers[m][sample_idx]
                for m in range(k)
                if all_answers[m][sample_idx]
            ]
            if votes:
                majority = Counter(votes).most_common(1)[0][0]
            else:
                majority = ""

            gt = data[sample_idx].get("ground_truth")
            if handler and hasattr(handler, 'is_voted_answer_correct'):
                reward = float(handler.is_voted_answer_correct(majority, gt))
            elif handler:
                formatted = handler.format_answer_for_check(majority)
                reward = float(handler.compute_reward(formatted, gt))
            else:
                reward = 0.0
                try:
                    if majority and float(majority) == float(gt):
                        reward = 1.0
                except (ValueError, TypeError):
                    if majority == gt:
                        reward = 1.0
            rewards.append(reward)

        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        correct = sum(1 for r in rewards if r > 0)
        results[k] = {"accuracy": avg_reward, "correct": correct, "total": num_samples}
        print(f"    K={k}: avg_reward={avg_reward:.4f} (correct={correct}/{num_samples})")

    print(f"  Ensemble done: {time.time()-t0:.1f}s")
    return results, all_responses

def compute_solution_density(scores: dict, base_score: float, margins=None):
    if margins is None:
        max_imp = max(scores.values()) - base_score if scores else 0
        margins = np.linspace(0, max(0.01, max_imp), 20).tolist()

    total = len(scores)
    if total == 0:
        return {m: 0.0 for m in margins}

    return {
        m: sum(1 for s in scores.values() if s >= base_score + m) / total
        for m in margins
    }

def compute_sigma_stats(scores: dict, sigma_values: list):
    stats = {}
    for sigma in sigma_values:
        s_scores = [s for (_, sig), s in scores.items() if sig == sigma]
        if s_scores:
            stats[sigma] = {
                "mean": float(np.mean(s_scores)),
                "std": float(np.std(s_scores)),
                "max": float(np.max(s_scores)),
                "min": float(np.min(s_scores)),
                "count": len(s_scores),
            }
    return stats

def _get_output_dir(base_dir, model_name, dataset):
    model_short = model_name.split("/")[-1]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(base_dir, f"{model_short}_{dataset}_{ts}")

def _save_results(out_dir, all_results):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    os.replace(tmp, path)
    return path

def _save_step_result(out_dir, step_name, step_data):
    steps_dir = os.path.join(out_dir, "steps")
    os.makedirs(steps_dir, exist_ok=True)
    path = os.path.join(steps_dir, f"{step_name}.json")
    with open(path, "w") as f:
        json.dump(step_data, f, indent=2, default=str)
    return path

def _check_step_done(out_dir, step_name):
    path = os.path.join(out_dir, "steps", f"{step_name}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def main():
    args = parse_args()

    tl_sigma_values = [float(s) for s in args.tl_sigma_values.split(",")]
    fw_sigma_values = [float(s) for s in args.fw_sigma_values.split(",")]
    top_k_ratios = [float(r) for r in args.top_k_ratios.split(",")]
    tl_config_names = [c.strip() for c in args.tl_configs.split(",")]

    model_short = args.model.split("/")[-1]
    out_dir = os.path.join(args.output_dir, f"{model_short}_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    logger = setup_logging(out_dir)
    log = logger

    log.info("=" * 60)
    log.info(f"TinyLoRA-RandOpt (vLLM)")
    log.info(f"  Model: {args.model}")
    log.info(f"  Dataset: {args.dataset}")
    log.info(f"  Population: {args.population_size}")
    log.info(f"  Engines: {args.num_engines}, TP: {args.tp}")
    log.info(f"  TinyLoRA configs: {tl_config_names}")
    log.info(f"  Compare FW-RandOpt: {args.compare_fw}")
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)

    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    from data_handlers import get_dataset_handler
    handler = get_dataset_handler(args.dataset)
    log.info(f"Handler: {handler.name}, max_tokens={handler.default_max_tokens}")

    test_n = args.test_samples
    train_data, test_data = load_data(args.dataset, args.train_samples, test_n)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    train_prompts = format_prompts(train_data, tokenizer=tokenizer)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    log.info(f"Data: train={len(train_data)}, test={len(test_data)}")

    engines = launch_engines(
        args.num_engines, args.model, args.precision,
        args.tp, args.gpu_memory, args.cuda_devices,
        max_model_len=args.max_model_len,
    )

    max_tokens = args.max_tokens if args.max_tokens else handler.default_max_tokens
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
    )
    log.info(f"max_tokens={max_tokens}")

    all_results = {
        "model": args.model,
        "dataset": args.dataset,
        "args": vars(args),
        "population_size": args.population_size,
        "start_time": datetime.now().isoformat(),
    }

    base_result = _check_step_done(out_dir, "base_eval")
    if base_result:
        log.info(f"[RESUME] Base eval loaded: test={base_result['base_test_accuracy']:.4f}")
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

    all_results["tinylora_randopt"] = {}

    for tl_name in tl_config_names:
        tl_cfg = TINYLORA_CONFIGS[tl_name]
        step_name = f"tl_randopt_{tl_name}"

        existing = _check_step_done(out_dir, step_name)
        if existing:
            log.info(f"[RESUME] TL-RandOpt [{tl_name}] loaded: δ(0)={existing.get('solution_density_0', '?')}")
            all_results["tinylora_randopt"][tl_name] = existing
            continue

        log.info(f"{'='*60}")
        log.info(f"TinyLoRA-RandOpt [{tl_name}] u={tl_cfg['u']}, ntie={tl_cfg['ntie']}")
        log.info(f"{'='*60}")

        tl_info = init_tinylora_on_engines(
            engines, rank=args.rank, u=tl_cfg["u"],
            ntie=tl_cfg["ntie"], seed=args.seed,
        )
        log.info(f"  v_dim={tl_info['v_dim']}, modules={tl_info['modules']}")

        ckpt_dir = os.path.join(out_dir, "checkpoints", step_name)
        scores = run_sampling(
            engines, train_prompts, train_data, sampling_params,
            args.population_size, tl_sigma_values,
            handler=handler,
            perturb_method="tl", seed=args.seed,
            checkpoint_dir=ckpt_dir,
        )

        sigma_stats = compute_sigma_stats(scores, tl_sigma_values)
        density = compute_solution_density(scores, base_train_acc)
        density_0 = sum(1 for s in scores.values() if s >= base_train_acc) / len(scores)

        log.info(f"  Solution density δ(0): {density_0:.4f}")
        for sig, st in sorted(sigma_stats.items()):
            log.info(f"    σ={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}, max={st['max']:.4f}")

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
            "config": tl_cfg,
            "v_dim": tl_info["v_dim"],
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
        _save_step_result(out_dir, step_name, step_result)

        responses_path = os.path.join(out_dir, "responses", f"{step_name}_responses.json")
        os.makedirs(os.path.dirname(responses_path), exist_ok=True)
        with open(responses_path, "w") as f:
            json.dump({str(k): v for k, v in ensemble_responses.items()}, f)
        all_results["tinylora_randopt"][tl_name] = step_result
        log.info(f"  Step [{step_name}] saved")

    if args.compare_fw:
        step_name = "fw_randopt"
        existing = _check_step_done(out_dir, step_name)
        if existing:
            log.info(f"[RESUME] FW-RandOpt loaded: δ(0)={existing.get('solution_density_0', '?')}")
            all_results["fullweight_randopt"] = existing
        else:
            log.info(f"{'='*60}")
            log.info("Full-Weight RandOpt (Neural Thickets baseline)")
            log.info(f"{'='*60}")

            ray.get([e.collective_rpc.remote("reset_to_base_weights", args=()) for e in engines])

            ckpt_dir = os.path.join(out_dir, "checkpoints", step_name)
            fw_scores = run_sampling(
                engines, train_prompts, train_data, sampling_params,
                args.population_size, fw_sigma_values,
                handler=handler,
                perturb_method="fw", seed=args.seed,
                checkpoint_dir=ckpt_dir,
            )

            fw_sigma_stats = compute_sigma_stats(fw_scores, fw_sigma_values)
            fw_density = compute_solution_density(fw_scores, base_train_acc)
            fw_density_0 = sum(1 for s in fw_scores.values() if s >= base_train_acc) / len(fw_scores)

            log.info(f"  Solution density δ(0): {fw_density_0:.4f}")
            for sig, st in sorted(fw_sigma_stats.items()):
                log.info(f"    σ={sig}: mean={st['mean']:.4f} ±{st['std']:.4f}, max={st['max']:.4f}")

            fw_sorted = sorted(fw_scores.items(), key=lambda x: x[1], reverse=True)
            fw_max_k = max(1, int(len(fw_scores) * max(top_k_ratios)))
            fw_top_k = [(s, sig, sc) for (s, sig), sc in fw_sorted[:fw_max_k]]

            fw_k_values = sorted(set(
                [1] + [max(1, int(len(fw_scores) * r)) for r in top_k_ratios]
            ))

            fw_ensemble, fw_responses = run_ensemble(
                engines, test_prompts, test_data, sampling_params,
                fw_top_k, perturb_method="fw", k_values=fw_k_values,
                handler=handler,
            )

            for k, v in fw_ensemble.items():
                log.info(f"    Ensemble K={k}: accuracy={v['accuracy']:.4f}")

            step_result = {
                "sigma_stats": {str(k): v for k, v in fw_sigma_stats.items()},
                "solution_density": {str(m): d for m, d in fw_density.items()},
                "solution_density_0": fw_density_0,
                "ensemble_results": {str(k): v for k, v in fw_ensemble.items()},
                "best_train_score": fw_top_k[0][2] if fw_top_k else 0,
                "all_scores": [{"seed": int(s), "sigma": float(sig), "score": float(sc)}
                               for (s, sig), sc in fw_scores.items()],
            }
            _save_step_result(out_dir, step_name, step_result)

            responses_path = os.path.join(out_dir, "responses", f"{step_name}_responses.json")
            os.makedirs(os.path.dirname(responses_path), exist_ok=True)
            with open(responses_path, "w") as f:
                json.dump({str(k): v for k, v in fw_responses.items()}, f)
            all_results["fullweight_randopt"] = step_result
            log.info(f"  Step [{step_name}] saved")

    all_results["end_time"] = datetime.now().isoformat()
    _save_results(out_dir, all_results)

    log.info(f"\n{'='*60}")
    log.info("SUMMARY")
    log.info(f"{'='*60}")
    log.info(f"Base test accuracy: {base_acc:.4f}")
    for tl_name, res in all_results.get("tinylora_randopt", {}).items():
        ens = res.get("ensemble_results", {})
        if ens:
            best_k = max(ens.items(), key=lambda x: x[1]["accuracy"])
            log.info(f"TL-RandOpt [{tl_name}] (v_dim={res.get('v_dim','?')}): "
                     f"δ(0)={res.get('solution_density_0','?'):.4f}, "
                     f"best_ensemble(K={best_k[0]})={best_k[1]['accuracy']:.4f}")
    if "fullweight_randopt" in all_results:
        fw = all_results["fullweight_randopt"]
        ens = fw.get("ensemble_results", {})
        if ens:
            best_k = max(ens.items(), key=lambda x: x[1]["accuracy"])
            log.info(f"FW-RandOpt: δ(0)={fw.get('solution_density_0','?'):.4f}, "
                     f"best_ensemble(K={best_k[0]})={best_k[1]['accuracy']:.4f}")

    log.info(f"\nAll results saved to {out_dir}")

    cleanup_engines(engines)

if __name__ == "__main__":
    main()
