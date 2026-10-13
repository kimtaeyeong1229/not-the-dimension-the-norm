
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKSPACE = os.path.dirname(os.path.dirname(_HERE))
for p in (_HERE, _WORKSPACE, os.path.join(_WORKSPACE, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm import SamplingParams
from data_handlers import get_dataset_handler
from transformers import AutoTokenizer

from run_vllm import load_data, format_prompts

from configs import (
    SWEEP_CONFIGS,
    SWEEP_ORDER,
    DEFAULT_MODEL,
    DEFAULT_DATASET,
    DEFAULT_SEEDS,
    DEFAULT_MAX_TOKENS,
)
from launcher import launch_engines_safe, cleanup_engines_safe
from pipeline import (
    run_single_config,
    evaluate_base_train,
    evaluate_base_test,
)

def setup_sweep_logging(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("hyperparameter-sweep")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(os.path.join(out_dir, "sweep.log"), mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    rv = logging.getLogger("tinylora_randopt")
    rv.setLevel(logging.INFO)
    if not rv.handlers:
        rv.addHandler(fh)
        rv.addHandler(ch)

    return logger

def parse_args():
    p = argparse.ArgumentParser(
        description="Hyper-parameter sweep"
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET)

    p.add_argument(
        "--seeds", type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated seeds; outer loop order (e.g. '42,1,2')",
    )
    p.add_argument(
        "--configs", type=str,
        default=",".join(SWEEP_ORDER),
        help="Comma-separated config ids to run (subset of SWEEP_ORDER)",
    )

    p.add_argument("--num_engines", type=int, default=4)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--precision", type=str, default="bfloat16")
    p.add_argument(
        "--gpu_memory", type=float, default=0.24,
        help="gpu_memory_utilization per engine (0.5B + 4 engines on H100 80GB → 0.24)",
    )
    p.add_argument(
        "--num_gpu_blocks_override", type=int, default=0,
        help=(
            "If >0, passes num_gpu_blocks_override to vLLM (bypasses profile race). "
            "Recommended 80000 for 4×0.5B on H100. Reads VLLM_NUM_GPU_BLOCKS env if 0."
        ),
    )
    p.add_argument("--cuda_devices", type=str, default=None)
    p.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)

    p.add_argument(
        "--output_dir", type=str,
        default="results/hyperparameter-sweep",
    )

    p.add_argument(
        "--smoke_population_cap", type=int, default=0,
        help="If >0, override every config's population_size to this value "
             "(for smoke tests only; real runs must use 0)",
    )
    p.add_argument(
        "--smoke_test_cap", type=int, default=0,
        help="If >0, cap test set to this size (smoke only)",
    )

    return p.parse_args()

def parse_seeds(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def parse_configs(s: str):
    ids = [c.strip() for c in s.split(",") if c.strip()]
    for cid in ids:
        if cid not in SWEEP_CONFIGS:
            raise ValueError(
                f"Unknown config id '{cid}'. Available: {list(SWEEP_CONFIGS)}"
            )
    return ids

def _load_or_compute_test_acc(
    base_dir, engines, test_prompts, test_data, sampling_params, handler, log
):
    path = os.path.join(base_dir, "test_acc.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        log.info(f"[base] reusing test_acc={d['accuracy']:.4f} (cached)")
        return float(d["accuracy"])

    acc = evaluate_base_test(
        engines, test_prompts, test_data, sampling_params, handler, log
    )
    os.makedirs(base_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"accuracy": acc, "n": len(test_data)}, f, indent=2)
    return acc

def _load_or_compute_train_acc(
    base_dir, ts, engines, train_prompts, train_data, sampling_params, handler, log
):
    path = os.path.join(base_dir, f"train_acc_ts{ts}.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        log.info(f"[base] reusing train_acc[ts={ts}]={d['accuracy']:.4f} (cached)")
        return float(d["accuracy"])

    acc = evaluate_base_train(
        engines, train_prompts, train_data, sampling_params, handler, log
    )
    os.makedirs(base_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"accuracy": acc, "n": len(train_data), "train_samples": ts}, f, indent=2)
    return acc

def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    config_ids = parse_configs(args.configs)

    nbo = args.num_gpu_blocks_override
    if nbo == 0:
        env_nbo = os.environ.get("VLLM_NUM_GPU_BLOCKS", "").strip()
        nbo = int(env_nbo) if env_nbo else 0
    nbo = nbo if nbo > 0 else None

    model_short = args.model.split("/")[-1]
    sweep_root = os.path.join(args.output_dir, f"{model_short}_{args.dataset}")
    os.makedirs(sweep_root, exist_ok=True)
    log = setup_sweep_logging(sweep_root)

    log.info("=" * 70)
    log.info("Hyper-parameter sweep")
    log.info("=" * 70)
    log.info(f"  model:        {args.model}")
    log.info(f"  dataset:      {args.dataset}")
    log.info(f"  seeds:        {seeds}")
    log.info(f"  configs:      {config_ids}")
    log.info(f"  num_engines:  {args.num_engines}  tp={args.tp}")
    log.info(f"  gpu_memory:   {args.gpu_memory}")
    log.info(f"  num_gpu_blocks_override: {nbo}")
    log.info(f"  max_tokens:   {args.max_tokens}")
    log.info(f"  output_dir:   {sweep_root}")
    log.info("=" * 70)

    with open(os.path.join(sweep_root, "sweep_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    handler = get_dataset_handler(args.dataset)
    log.info(f"  handler: {handler.name}, default_max_tokens={handler.default_max_tokens}")

    max_ts = max(SWEEP_CONFIGS[c].train_samples for c in config_ids)
    log.info(f"  max train_samples needed: {max_ts}")

    train_data_full, test_data = load_data(args.dataset, max_ts, None)
    if args.smoke_test_cap and len(test_data) > args.smoke_test_cap:
        log.info(f"  [smoke] truncating test set {len(test_data)} → {args.smoke_test_cap}")
        test_data = test_data[: args.smoke_test_cap]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    test_prompts = format_prompts(test_data, tokenizer=tokenizer)
    log.info(f"  data: train_full={len(train_data_full)}, test={len(test_data)}")

    engines = launch_engines_safe(
        num_engines=args.num_engines,
        model_name=args.model,
        precision=args.precision,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory,
        cuda_devices=args.cuda_devices,
        num_gpu_blocks_override=nbo,
        log=log,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    distinct_ts = sorted({SWEEP_CONFIGS[c].train_samples for c in config_ids})
    log.info(f"  distinct train_samples for base eval: {distinct_ts}")

    base_dir = os.path.join(sweep_root, "base")

    try:
        log.info("-" * 70)
        log.info("[base] evaluating base model on test set")
        log.info("-" * 70)
        base_test_acc = _load_or_compute_test_acc(
            base_dir, engines, test_prompts, test_data, sampling_params, handler, log
        )

        log.info("-" * 70)
        log.info("[base] evaluating base model on each train_samples slice")
        log.info("-" * 70)
        base_train_by_ts = {}
        for ts in distinct_ts:
            tdata = train_data_full[:ts]
            tprompts = format_prompts(tdata, tokenizer=tokenizer)
            base_train_by_ts[ts] = _load_or_compute_train_acc(
                base_dir, ts, engines, tprompts, tdata,
                sampling_params, handler, log,
            )

        sweep_t0 = time.time()
        completed = 0
        total_cells = len(seeds) * len(config_ids)

        for seed in seeds:
            for config_id in config_ids:
                cell_t0 = time.time()
                config = SWEEP_CONFIGS[config_id]

                if args.smoke_population_cap and config.population_size > args.smoke_population_cap:
                    from configs import SweepConfig as _SC
                    config = _SC(
                        id=config.id,
                        sigma_values=config.sigma_values,
                        k_values=config.k_values,
                        population_size=args.smoke_population_cap,
                        train_samples=config.train_samples,
                        rank=config.rank,
                    )
                    log.info(
                        f"  [smoke] {config_id}: N capped to {args.smoke_population_cap}"
                    )

                ts = config.train_samples
                train_data = train_data_full[:ts]
                train_prompts = format_prompts(train_data, tokenizer=tokenizer)

                cell_dir = os.path.join(
                    sweep_root, f"seed_{seed}", config_id
                )

                run_single_config(
                    engines=engines,
                    config=config,
                    seed=seed,
                    train_data=train_data,
                    train_prompts=train_prompts,
                    test_data=test_data,
                    test_prompts=test_prompts,
                    sampling_params=sampling_params,
                    handler=handler,
                    base_train_acc=base_train_by_ts[ts],
                    base_test_acc=base_test_acc,
                    out_dir=cell_dir,
                    log=log,
                )

                completed += 1
                cell_elapsed = time.time() - cell_t0
                total_elapsed = time.time() - sweep_t0
                avg_per_cell = total_elapsed / completed
                remaining = total_cells - completed
                eta = remaining * avg_per_cell
                log.info(
                    f"[progress] {completed}/{total_cells} cells done "
                    f"(seed={seed} {config_id}: {cell_elapsed:.1f}s, "
                    f"ETA {eta/3600:.2f}h)"
                )

        log.info("=" * 70)
        log.info(
            f"SWEEP COMPLETE in {(time.time()-sweep_t0)/3600:.2f}h "
            f"({completed}/{total_cells} cells)"
        )
        log.info("=" * 70)

    finally:
        log.info("[cleanup] killing engines and shutting down Ray")
        cleanup_engines_safe(engines)

if __name__ == "__main__":
    main()
