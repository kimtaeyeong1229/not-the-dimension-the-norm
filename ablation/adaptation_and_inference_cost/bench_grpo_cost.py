
"""Cost measurement wrapper for the TinyLoRA+GRPO baseline.

Calls main() of `ablation/grpo_baseline/run_grpo.py` as is, **without modifying it**,
then additionally records the process's peak GPU memory and total wall-clock.
(run_grpo.py itself records only train_time_sec, not memory.)

Usage
  python3 ablation/adaptation_and_inference_cost/bench_grpo_cost.py --bench_out results/ablation/2_cost/grpo_seed42 \
      -- --train_samples 200 --num_epochs 1 --group_size 4 --max_new_tokens 256 \
         --seed 42 --skip_base_eval --output_dir results/ablation/2_cost/grpo_seed42/run
"""

import argparse
import json
import os
import sys
import time

import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--bench_out", required=True,
                    help="Directory to write the cost report (json) to")
    ap.add_argument("--label", default="grpo")
    bench_args, passthrough = ap.parse_known_args()

    # Pass the arguments after the '--' separator to run_grpo as is
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    os.makedirs(bench_args.bench_out, exist_ok=True)

    from ablation.grpo_baseline import run_grpo

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    argv_backup = sys.argv
    sys.argv = ["run_grpo.py"] + passthrough
    t0 = time.perf_counter()
    status = "ok"
    try:
        run_grpo.main()
    except SystemExit as e:      # normal exit, e.g. from argparse
        status = f"systemexit:{e.code}"
    except Exception as e:
        status = f"error:{type(e).__name__}: {e}"
        raise
    finally:
        total_sec = time.perf_counter() - t0
        sys.argv = argv_backup

        report = {
            "label": bench_args.label,
            "status": status,
            "passthrough_args": passthrough,
            "total_wall_clock_sec": total_sec,
        }
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            report["mem"] = {
                "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "device_total_bytes": int(total),
            }

        # Merge the training time/accuracy from the results.json written by run_grpo
        out_dir = None
        for i, a in enumerate(passthrough):
            if a == "--output_dir" and i + 1 < len(passthrough):
                out_dir = passthrough[i + 1]
        if out_dir:
            rp = os.path.join(out_dir, "results.json")
            if os.path.exists(rp):
                with open(rp) as f:
                    r = json.load(f)
                report["grpo"] = {
                    "v_dim": r.get("v_dim"),
                    "train_time_sec": r.get("train_time_sec"),
                    "base_accuracy": r.get("base_accuracy"),
                    "final_accuracy": r.get("final_accuracy"),
                    "num_epochs": r.get("args", {}).get("num_epochs"),
                    "train_samples": r.get("args", {}).get("train_samples"),
                    "group_size": r.get("args", {}).get("group_size"),
                    "max_new_tokens": r.get("args", {}).get("max_new_tokens"),
                    "n_history_steps": len(r.get("history", []) or []),
                }
                g = report["grpo"]
                if g["train_time_sec"] and g["train_samples"] and g["num_epochs"]:
                    rollouts = g["train_samples"] * g["num_epochs"]
                    report["grpo"]["sec_per_train_sample_epoch"] = (
                        g["train_time_sec"] / rollouts
                    )
                    report["grpo"]["generated_sequences"] = rollouts * (g["group_size"] or 1)

        path = os.path.join(bench_args.bench_out, f"cost_{bench_args.label}.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n[bench_grpo_cost] saved: {path}")
        print(f"[bench_grpo_cost] total={total_sec:.1f}s "
              f"peak_alloc={report.get('mem', {}).get('max_allocated_bytes', 0)/2**30:.2f}GiB")


if __name__ == "__main__":
    main()
