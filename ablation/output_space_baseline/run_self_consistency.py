"""E6: output-space control - self-consistency (temperature sampling + majority vote).

Question - is the gain of E1's selection-free weight-noise ensemble (+9.9%p) due to it being "weight-space",
or does any output diversification + voting work? We check whether drawing K answers from the base model
**without perturbation** via temperature sampling and taking a majority vote gives the same gain.

- If it does: the weight-space framing fails (report honestly)
- If not / if different: establishes that "weight noise gives something different from output sampling"

The protocol mirrors E1 - same full test set (1319), same K grid, same voting and scoring path
(mirrors the extract_answer_for_voting / is_voted_answer_correct logic of `run_ensemble`).
Sweeps temperature in {0.4, 0.7, 1.0}, matching E1's sigma grid.
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")

from vllm import SamplingParams


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--n_samples", type=int, default=100)
    p.add_argument("--k_values", default="1,10,40,50,100")
    p.add_argument("--num_engines", type=int, default=2)
    p.add_argument("--gpu_memory", type=float, default=0.40)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def extract_answers(outputs, data, handler, extract_extra):
    """outputs[i].outputs[j] = j-th sample for prompt i. Mirrors run_ensemble extraction logic."""
    per_sample = []
    for i, out in enumerate(outputs):
        row = []
        for o in out.outputs:
            resp = o.text
            if handler and hasattr(handler, "extract_answer_for_voting"):
                kw = {}
                if "numbers" in extract_extra:
                    kw["numbers"] = data[i].get("numbers")
                r = handler.extract_answer_for_voting(resp, **kw)
                ans = (r[0] if r[1] else "") if isinstance(r, tuple) else r
            elif handler:
                ans = handler.extract_answer(resp)
            else:
                ans = ""
            row.append(ans)
        per_sample.append(row)
    return per_sample


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "results.json")
    if os.path.exists(out_path):
        print(f"[e6] {out_path} already exists - skip")
        return

    import inspect
    import ray
    from data_handlers import get_dataset_handler
    from run_vllm import load_data, format_prompts, score_outputs
    from vllm_engine import launch_engines, cleanup_engines
    from transformers import AutoTokenizer

    k_values = [int(x) for x in args.k_values.split(",")]
    handler = get_dataset_handler(args.dataset)
    # train_n=200 required: for datasets that split one file into train/test (countdown, math500, etc.),
    # test = file[train_n:], so the same 200 as the perturbation runner (train=200) keeps the test set aligned
    _, test_data = load_data(args.dataset, 200, args.test_samples)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = format_prompts(test_data, tokenizer=tok)
    print(f"[e6] T={args.temperature} seed={args.seed} test={len(test_data)} "
          f"n={args.n_samples}", flush=True)

    extract_extra = set()
    if handler and hasattr(handler, "extract_answer_for_voting"):
        extract_extra = set(
            inspect.signature(handler.extract_answer_for_voting).parameters)

    engines = launch_engines(
        num_engines=args.num_engines, model_name=args.model,
        gpu_memory_utilization=args.gpu_memory,
    )

    sp_greedy = SamplingParams(temperature=0.0, max_tokens=handler.default_max_tokens)
    base_out = ray.get(engines[0].generate.remote(prompts, sp_greedy, use_tqdm=False))
    base_acc = score_outputs(base_out, test_data, handler=handler)
    print(f"[e6] base(greedy) = {base_acc:.4f}", flush=True)

    # no perturbation - base weights as is, sampling only. Split prompts across engines.
    sp = SamplingParams(
        temperature=args.temperature, top_p=args.top_p,
        max_tokens=handler.default_max_tokens,
        n=args.n_samples, seed=args.seed,
    )
    import time
    t0 = time.time()
    ne = len(engines)
    chunks = [list(range(i, len(prompts), ne)) for i in range(ne)]
    outs = ray.get([
        engines[i].generate.remote([prompts[j] for j in chunks[i]], sp, use_tqdm=False)
        for i in range(ne)
    ])
    el = time.time() - t0
    print(f"[e6] sampling done ({el:.0f}s)", flush=True)

    # reassemble in original order
    outputs = [None] * len(prompts)
    for i in range(ne):
        for pos, j in enumerate(chunks[i]):
            outputs[j] = outs[i][pos]

    answers = extract_answers(outputs, test_data, handler, extract_extra)
    with open(os.path.join(args.output_dir, "answers.json"), "w") as f:
        json.dump(answers, f)

    results = {}
    for k in k_values:
        rewards = []
        for idx in range(len(test_data)):
            votes = [a for a in answers[idx][:k] if a]
            majority = Counter(votes).most_common(1)[0][0] if votes else ""
            gt = test_data[idx].get("ground_truth")
            if handler and hasattr(handler, "is_voted_answer_correct"):
                r = float(handler.is_voted_answer_correct(majority, gt))
            else:
                formatted = handler.format_answer_for_check(majority)
                r = float(handler.compute_reward(formatted, gt))
            rewards.append(r)
        results[str(k)] = {"accuracy": sum(rewards) / len(rewards)}
    print("[e6] " + " ".join(f"K{k}={results[str(k)]['accuracy']:.4f}"
                             for k in k_values), flush=True)

    out = {
        "args": vars(args), "base_greedy": base_acc,
        "self_consistency": results, "sampling_seconds": el,
        "end_time": datetime.now().isoformat(),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[e6] saved: {out_path}", flush=True)
    cleanup_engines(engines)


if __name__ == "__main__":
    main()
