
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from src.tinylora import TinyLoRAModel
from data_handlers.gsm8k import GSM8KHandler
from ablation.grpo_baseline.grpo_trainer import (
    GRPOConfig, TinyLoRAGRPOTrainer,
)

def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log = logging.getLogger("grpo")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(os.path.join(output_dir, "experiment.log"), mode="a")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    log.addHandler(ch)
    return log

@torch.no_grad()
def evaluate(model, tokenizer, handler, test_data, max_new_tokens,
             device="cuda", log=None, batch_size=16):
    model.eval()
    rewards = []
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        for i in range(0, len(test_data), batch_size):
            chunk = test_data[i : i + batch_size]
            prompt_texts = [
                tokenizer.apply_chat_template(
                    s["messages"], tokenize=False, add_generation_prompt=True,
                )
                for s in chunk
            ]
            enc = tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for j, sample in enumerate(chunk):
                response_ids = out[j, prompt_len:]
                response_text = tokenizer.decode(
                    response_ids, skip_special_tokens=True,
                )
                rewards.append(
                    float(handler.compute_reward(response_text, sample["ground_truth"]))
                )
            if log and ((i // batch_size + 1) % 4 == 0 or i + batch_size >= len(test_data)):
                log.info(
                    f"  eval {len(rewards)}/{len(test_data)}: running acc="
                    f"{np.mean([r > 0 for r in rewards]):.4f}"
                )
    finally:
        tokenizer.padding_side = prev_side
    acc = float(np.mean([r > 0 for r in rewards])) if rewards else 0.0
    return acc, rewards

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--u", type=int, default=1)
    p.add_argument("--ntie", type=int, default=10)
    p.add_argument("--target_modules", type=str,
                   default="v_proj,o_proj,up_proj,down_proj",
                   help="Comma-separated module name patterns")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--inner_epochs", type=int, default=1)
    p.add_argument("--kl_beta", type=float, default=0.0,
                   help="KL(pi||pi_ref) penalty coef; pi_ref=base (v=0). "
                        "0=disabled (no ref forward). Paper uses 0.001.")
    p.add_argument("--sample_temperature", type=float, default=1.0)
    p.add_argument("--sample_top_p", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_prompt_len", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=16,
                   help="Batch size for greedy eval (left-padded)")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--dtype", default="float32",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--skip_base_eval", action="store_true")
    p.add_argument("--skip_final_eval", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="Tiny smoke run: 5 train/5 test, 1 epoch, G=2, max_new=128")
    return p.parse_args()

def main():
    args = parse_args()

    if args.smoke:
        args.train_samples = 5
        args.test_samples = 5
        args.num_epochs = 1
        args.batch_size = 5
        args.group_size = 2
        args.max_new_tokens = 128

    model_short = args.model.split("/")[-1]
    if args.output_dir is None:
        suffix = "_smoke" if args.smoke else ""
        args.output_dir = os.path.join(
            REPO_ROOT, "results", "grpo_baseline",
            f"{model_short}_{args.dataset}",
            f"lr{args.lr}_seed{args.seed}{suffix}",
        )

    os.makedirs(args.output_dir, exist_ok=True)
    log = setup_logging(args.output_dir)
    log.info(f"Args: {json.dumps(vars(args), indent=2)}")

    with open(os.path.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    log.info(f"Loading model {args.model}...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype,
    ).to("cuda")

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    tinylora = TinyLoRAModel(
        base_model,
        rank=args.rank, u=args.u, ntie=args.ntie,
        target_modules=target_modules,
        seed=args.seed,
    )
    tinylora.v_params.to("cuda")
    v_dim = tinylora.get_total_v_dim()
    log.info(
        f"TinyLoRA wrapped: v_dim={v_dim}, "
        f"v_groups={len(tinylora.v_params)}, "
        f"modules={len(tinylora.module_data)}, "
        f"target_modules={target_modules}"
    )

    handler = GSM8KHandler()
    train_path = os.path.join(REPO_ROOT, "data", "gsm8k", "train.parquet")
    test_path = os.path.join(REPO_ROOT, "data", "gsm8k", "test.parquet")
    train_data = handler.load_data(train_path, "train", args.train_samples)
    test_data = handler.load_data(test_path, "test", args.test_samples)
    log.info(f"Train: {len(train_data)}, Test: {len(test_data)}")

    base_acc = None
    if not args.skip_base_eval:
        log.info("--- Base eval (v=0) ---")
        t0 = time.time()
        base_acc, _ = evaluate(
            tinylora, tokenizer, handler, test_data,
            args.max_new_tokens, log=log,
            batch_size=args.eval_batch_size,
        )
        log.info(f"Base accuracy: {base_acc:.4f} ({time.time()-t0:.1f}s)")

    cfg = GRPOConfig(
        group_size=args.group_size,
        clip_eps=args.clip_eps,
        inner_epochs=args.inner_epochs,
        lr=args.lr,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        sample_temperature=args.sample_temperature,
        sample_top_p=args.sample_top_p,
        max_new_tokens=args.max_new_tokens,
        max_prompt_len=args.max_prompt_len,
        seed=args.seed,
        device="cuda",
        grad_clip=args.grad_clip,
        kl_beta=args.kl_beta,
    )
    trainer = TinyLoRAGRPOTrainer(tinylora, tokenizer, handler, cfg)
    log.info(f"--- GRPO Training (lr={args.lr}, seed={args.seed}) ---")
    t0 = time.time()
    history = trainer.train(train_data)
    train_time = time.time() - t0
    log.info(f"Training took {train_time:.1f}s")

    final_acc = None
    if not args.skip_final_eval:
        log.info("--- Final eval ---")
        t0 = time.time()
        final_acc, _ = evaluate(
            tinylora, tokenizer, handler, test_data,
            args.max_new_tokens, log=log,
            batch_size=args.eval_batch_size,
        )
        log.info(
            f"Final accuracy: {final_acc:.4f} ({time.time()-t0:.1f}s)"
        )
        if base_acc is not None:
            log.info(
                f"Improvement: {base_acc:.4f} -> {final_acc:.4f} "
                f"(Δ={final_acc-base_acc:+.4f})"
            )

    v_final = tinylora.get_v_vector().detach().cpu().tolist()

    results = {
        "args": vars(args),
        "v_dim": v_dim,
        "base_accuracy": base_acc,
        "final_accuracy": final_acc,
        "improvement": (
            (final_acc - base_acc)
            if (base_acc is not None and final_acc is not None)
            else None
        ),
        "train_time_sec": train_time,
        "history": history,
        "v_final": v_final,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Results saved to {args.output_dir}/results.json")

if __name__ == "__main__":
    main()
