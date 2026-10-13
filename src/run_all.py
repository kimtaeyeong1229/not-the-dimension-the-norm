
import argparse
import json
import os
import sys
import time

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_configs import (
    MODELS, TINYLORA_CONFIGS, RANDOPT_CONFIGS, BENCHMARKS,
    get_randopt_config, list_models,
)
from tinylora import TinyLoRAModel
from randopt_tinylora import RandOptConfig, TinyLoRARandOpt
from baselines import FullWeightRandOpt, FullWeightRandOptConfig
from evaluation import GSM8KEvaluator, make_evaluate_fn, make_extract_answer_fn

def get_device(requested: str = "auto") -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return requested

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=str, default=None,
                   help="Comma-separated model keys (default: all)")
    p.add_argument("--max_size_b", type=float, default=None,
                   help="Max model size in billions")
    p.add_argument("--tl_configs", type=str, default="tiny,small",
                   help="TinyLoRA configs to sweep")
    p.add_argument("--benchmark", type=str, default="gsm8k")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--cpu_test", action="store_true",
                   help="Use minimal samples for CPU testing")
    p.add_argument("--test_mode", action="store_true",
                   help="Synthetic model pipeline test")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def load_data(benchmark: str, train_n: int, test_n: int):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if benchmark == "gsm8k":
        local_train = os.path.join(project_root, "data", "gsm8k", "train.json")
        local_test = os.path.join(project_root, "data", "gsm8k", "test.json")
        if os.path.exists(local_train):
            with open(local_train) as f:
                train = json.load(f)[:train_n]
            with open(local_test) as f:
                test = json.load(f)[:test_n]
            return train, test

        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main")
        def conv(item):
            a = item["answer"]
            gt = a.split("####")[-1].strip() if "####" in a else a
            return {"question": item["question"], "answer": a, "ground_truth": gt}
        return [conv(x) for x in list(ds["train"])[:train_n]], \
               [conv(x) for x in list(ds["test"])[:test_n]]

    raise ValueError(f"Unknown benchmark: {benchmark}")

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

def run_single_model(
    model_key: str,
    model_cfg: dict,
    tl_configs: list,
    train_data: list,
    test_data: list,
    randopt_cfg: dict,
    device: str,
    max_new_tokens: int,
    seed: int,
):
    print(f"\n{'='*60}")
    print(f"MODEL: {model_key} ({model_cfg['params_b']}B) — {model_cfg['name']}")
    print(f"{'='*60}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    print(f"Loading {model_cfg['name']} on {device} ({dtype})...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        torch_dtype=dtype,
        device_map=device if device != "cpu" else None,
        trust_remote_code=True,
    )
    if device == "cpu":
        model = model.to("cpu")
    model.eval()

    load_time = time.time() - t0
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Loaded in {load_time:.1f}s — {param_count:,} params")

    evaluator = GSM8KEvaluator(tokenizer, max_new_tokens=max_new_tokens)
    eval_fn = make_evaluate_fn(evaluator)
    extract_fn = make_extract_answer_fn(evaluator)

    results = {
        "model": model_key,
        "model_name": model_cfg["name"],
        "params_b": model_cfg["params_b"],
        "param_count": param_count,
        "device": device,
        "load_time": load_time,
    }

    print("\nEvaluating base model...")
    t0 = time.time()
    base_acc = eval_fn(model, test_data)
    base_time = time.time() - t0
    results["base_accuracy"] = base_acc
    results["base_eval_time"] = base_time
    print(f"Base accuracy: {base_acc:.4f} ({base_time:.1f}s)")

    print(f"\n--- Full-Weight RandOpt (Neural Thickets baseline) ---")
    fw_cfg = FullWeightRandOptConfig(
        population_size=randopt_cfg["population_size"],
        sigma_values=randopt_cfg["fw_sigma_values"],
        seed=seed,
        device=device,
    )
    fw = FullWeightRandOpt(model, fw_cfg)

    t0 = time.time()
    fw.run_sampling(train_data, eval_fn)
    fw_time = time.time() - t0

    fw_density = fw.compute_solution_density(base_acc)
    fw_top = fw.select_top_k(k=max(1, int(fw_cfg.population_size * 0.1)))

    results["fullweight_randopt"] = {
        "solution_density": fw_density,
        "sigma_stats": {str(k): v for k, v in fw.sigma_stats.items()},
        "best_score": fw_top[0][2] if fw_top else 0,
        "sampling_time": fw_time,
        "time_per_eval": fw_time / (fw_cfg.population_size * len(fw_cfg.sigma_values)),
    }
    print(f"FW-RandOpt: density={fw_density:.4f}, best={fw_top[0][2]:.4f}, time={fw_time:.1f}s")

    results["tinylora_randopt"] = {}

    for tl_key in tl_configs:
        tl_cfg = TINYLORA_CONFIGS[tl_key]
        print(f"\n--- TinyLoRA-RandOpt [{tl_key}] u={tl_cfg['u']}, ntie={tl_cfg['ntie']} ---")

        tinylora = TinyLoRAModel(
            model, rank=tl_cfg["rank"], u=tl_cfg["u"], ntie=tl_cfg["ntie"],
            target_modules=TARGET_MODULES, seed=seed,
        )
        v_dim = tinylora.get_total_v_dim()
        n_params = tinylora.total_trainable_params()
        print(f"  v_dim={v_dim}, trainable_params={n_params}")

        ro_cfg = RandOptConfig(
            population_size=randopt_cfg["population_size"],
            sigma_values=randopt_cfg["tl_sigma_values"],
            top_k_ratios=randopt_cfg["top_k_ratios"],
            seed=seed,
            device=device,
        )
        randopt = TinyLoRARandOpt(tinylora, ro_cfg)

        t0 = time.time()
        randopt.run_sampling(train_data, eval_fn)
        tl_time = time.time() - t0

        tl_density = randopt.compute_solution_density(base_score=base_acc)

        max_k = max(1, int(len(randopt.perturbation_scores) * max(ro_cfg.top_k_ratios)))
        top_k = randopt.select_top_k(k=max_k)
        k_values = sorted(set(
            [1] + [max(1, int(len(randopt.perturbation_scores) * r)) for r in ro_cfg.top_k_ratios]
        ))

        t0_ens = time.time()
        ensemble_res = randopt.run_ensemble_evaluation(
            test_data, eval_fn, extract_fn, top_k, k_values=k_values,
        )
        ens_time = time.time() - t0_ens

        results["tinylora_randopt"][tl_key] = {
            "u": tl_cfg["u"],
            "ntie": tl_cfg["ntie"],
            "v_dim": v_dim,
            "trainable_params": n_params,
            "solution_density": tl_density,
            "sigma_stats": {str(k): v for k, v in randopt.sigma_stats.items()},
            "best_score": top_k[0][2] if top_k else 0,
            "ensemble_results": {str(k): v for k, v in ensemble_res.items()},
            "sampling_time": tl_time,
            "ensemble_time": ens_time,
            "time_per_eval": tl_time / (ro_cfg.population_size * len(ro_cfg.sigma_values)),
        }

        print(f"  density={tl_density:.4f}, best={top_k[0][2]:.4f}, time={tl_time:.1f}s")

        tinylora.set_v_vector(torch.zeros(v_dim))
        tinylora.remove_hooks()

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    return results

def run_test_mode():
    print("=" * 60)
    print("TEST MODE: Synthetic model pipeline verification")
    print("=" * 60)

    class FakeTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers_0_self_attn_q_proj = torch.nn.Linear(64, 64)
            self.layers_0_self_attn_k_proj = torch.nn.Linear(64, 64)
            self.layers_0_self_attn_v_proj = torch.nn.Linear(64, 64)
            self.layers_0_self_attn_o_proj = torch.nn.Linear(64, 64)
            self.layers_0_mlp_up_proj = torch.nn.Linear(64, 128)
            self.layers_0_mlp_down_proj = torch.nn.Linear(128, 64)
            self.layers_0_mlp_gate_proj = torch.nn.Linear(64, 128)
            self.layers_1_self_attn_q_proj = torch.nn.Linear(64, 64)
            self.layers_1_self_attn_k_proj = torch.nn.Linear(64, 64)
            self.layers_1_self_attn_v_proj = torch.nn.Linear(64, 64)
            self.layers_1_self_attn_o_proj = torch.nn.Linear(64, 64)
            self.layers_1_mlp_up_proj = torch.nn.Linear(64, 128)
            self.layers_1_mlp_down_proj = torch.nn.Linear(128, 64)
            self.layers_1_mlp_gate_proj = torch.nn.Linear(64, 128)

        def forward(self, x):
            q = self.layers_0_self_attn_q_proj(x)
            k = self.layers_0_self_attn_k_proj(x)
            v = self.layers_0_self_attn_v_proj(x)
            x = self.layers_0_self_attn_o_proj(q + k + v)
            up = self.layers_0_mlp_up_proj(x)
            gate = self.layers_0_mlp_gate_proj(x)
            x = self.layers_0_mlp_down_proj(torch.relu(up) * torch.sigmoid(gate))
            q = self.layers_1_self_attn_q_proj(x)
            k = self.layers_1_self_attn_k_proj(x)
            v = self.layers_1_self_attn_v_proj(x)
            x = self.layers_1_self_attn_o_proj(q + k + v)
            up = self.layers_1_mlp_up_proj(x)
            gate = self.layers_1_mlp_gate_proj(x)
            x = self.layers_1_mlp_down_proj(torch.relu(up) * torch.sigmoid(gate))
            return x

    model = FakeTransformer()
    base_params = sum(p.numel() for p in model.parameters())
    print(f"Synthetic model: {base_params} params (2 layers, 7 modules each)")

    test_input = torch.randn(4, 64)
    def eval_fn(m, data):
        with torch.no_grad():
            return float(m(test_input).norm().item())
    dummy_data = [{"x": 1} for _ in range(5)]
    dummy_test = [{"x": 1, "answer": "0", "ground_truth": "0"} for _ in range(5)]

    base_score = eval_fn(model, dummy_data)
    print(f"Base score: {base_score:.4f}")

    print("\n--- Full-Weight RandOpt ---")
    fw = FullWeightRandOpt(model, FullWeightRandOptConfig(
        population_size=20, sigma_values=[0.01, 0.05], seed=42,
    ))
    t0 = time.time()
    fw.run_sampling(dummy_data, eval_fn)
    fw_time = time.time() - t0
    fw_density = fw.compute_solution_density(base_score)
    print(f"density={fw_density:.4f}, time={fw_time:.3f}s")

    all_results = {}
    for tl_key, tl_cfg in TINYLORA_CONFIGS.items():
        print(f"\n--- TinyLoRA [{tl_key}] u={tl_cfg['u']}, ntie={tl_cfg['ntie']} ---")
        tinylora = TinyLoRAModel(
            model, rank=tl_cfg["rank"], u=tl_cfg["u"], ntie=tl_cfg["ntie"],
            target_modules=TARGET_MODULES, seed=42,
        )
        v_dim = tinylora.get_total_v_dim()
        n_params = tinylora.total_trainable_params()
        print(f"  v_dim={v_dim}, params={n_params}")

        v_info = tinylora.get_v_param_info()
        for vk, info in sorted(v_info.items()):
            print(f"    {vk}: dim={info['dim']}, shared_by={info['num_modules']}")

        ro = TinyLoRARandOpt(tinylora, RandOptConfig(
            population_size=20, sigma_values=[0.1, 0.5, 1.0], seed=42,
        ))
        t0 = time.time()
        ro.run_sampling(dummy_data, eval_fn)
        tl_time = time.time() - t0
        tl_density = ro.compute_solution_density(base_score=base_score)
        print(f"  density={tl_density:.4f}, time={tl_time:.3f}s")

        all_results[tl_key] = {
            "v_dim": v_dim, "params": n_params,
            "density": tl_density, "time": tl_time,
        }
        tinylora.set_v_vector(torch.zeros(v_dim))
        tinylora.remove_hooks()

    print(f"\n{'='*60}")
    print(f"{'Config':<15} {'v_dim':<8} {'Params':<8} {'Density':<10} {'Time(s)':<10}")
    print(f"{'-'*60}")
    print(f"{'FW-RandOpt':<15} {base_params:<8} {base_params:<8} {fw_density:<10.4f} {fw_time:<10.3f}")
    for k, v in all_results.items():
        print(f"{k:<15} {v['v_dim']:<8} {v['params']:<8} {v['density']:<10.4f} {v['time']:<10.3f}")
    print(f"{'='*60}")
    print("TEST MODE PASSED")

def main():
    args = parse_args()

    if args.test_mode:
        run_test_mode()
        return

    device = get_device(args.device)

    if args.models:
        model_keys = [k.strip() for k in args.models.split(",")]
    else:
        model_keys = [k for k, _ in list_models(max_size_b=args.max_size_b)]

    tl_configs = [c.strip() for c in args.tl_configs.split(",")]

    for k in model_keys:
        assert k in MODELS, f"Unknown model: {k}. Available: {list(MODELS.keys())}"
    for c in tl_configs:
        assert c in TINYLORA_CONFIGS, f"Unknown TinyLoRA config: {c}"

    print(f"Models: {model_keys}")
    print(f"TinyLoRA configs: {tl_configs}")
    print(f"Benchmark: {args.benchmark}")
    print(f"Device: {device}")

    bench = BENCHMARKS[args.benchmark]
    if args.cpu_test:
        train_n, test_n = 5, 5
    else:
        train_n, test_n = bench["train_samples"], bench["test_samples"]

    print(f"\nLoading {args.benchmark} data (train={train_n}, test={test_n})...")
    train_data, test_data = load_data(args.benchmark, train_n, test_n)

    all_results = {}
    for model_key in model_keys:
        model_cfg = MODELS[model_key]
        randopt_cfg = get_randopt_config(model_cfg["params_b"], cpu_test=args.cpu_test)

        try:
            result = run_single_model(
                model_key, model_cfg, tl_configs,
                train_data, test_data, randopt_cfg,
                device, args.max_new_tokens, args.seed,
            )
            all_results[model_key] = result
        except Exception as e:
            print(f"\nERROR on {model_key}: {e}")
            all_results[model_key] = {"error": str(e)}

    out_dir = os.path.join(args.output_dir, f"batch_{args.benchmark}_{device}")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print("FINAL COMPARISON")
    print(f"{'='*70}")
    print(f"{'Model':<20} {'Size':<6} {'Base':<8} {'FW-Dens':<10} ", end="")
    for c in tl_configs:
        print(f"{'TL-'+c:<12} ", end="")
    print()
    print("-" * 70)

    for mk in model_keys:
        r = all_results.get(mk, {})
        if "error" in r:
            print(f"{mk:<20} ERROR: {r['error']}")
            continue
        fw_d = r.get("fullweight_randopt", {}).get("solution_density", "—")
        print(f"{mk:<20} {r.get('params_b','?'):<6} {r.get('base_accuracy','?'):<8} {fw_d:<10} ", end="")
        for c in tl_configs:
            tl_d = r.get("tinylora_randopt", {}).get(c, {}).get("solution_density", "—")
            print(f"{tl_d:<12} ", end="")
        print()

    print(f"\nResults saved to {out_dir}")

if __name__ == "__main__":
    main()
