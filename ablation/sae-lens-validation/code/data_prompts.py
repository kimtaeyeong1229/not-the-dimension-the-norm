"""
Load math500 train prompts the same way data_handlers/math500_handler.py does
(chat-templated for Instruct models).  Returns a fixed-order list of strings.
"""
from __future__ import annotations
import json
import os
import sys

REPO = "/root/tinylora_with_neuralThicket"
sys.path.insert(0, REPO)

from data_handlers.math500 import MATH500Handler  # noqa: E402
from transformers import AutoTokenizer


MATH500_PATH = "/root/tinylora_with_neuralThicket/data/math-500/test.jsonl"


def get_math500_prompts(n: int = 50, start_index: int = 0,
                        model_id: str = "meta-llama/Llama-3.1-8B-Instruct"):
    """Returns list of dicts {prompt, example}.

    `prompt` is chat-template applied so the model sees exactly what eval saw.
    For activation capture only -- no generation needed.

    The first 200 rows of MATH-500's test.jsonl are what
    src/run_vllm.py used as "train_samples=200" for the RandOpt search,
    and rows 200..500 are "test".  We default to rows 0..n (the same set
    used to score perturbations).
    """
    handler = MATH500Handler()
    rows = handler.load_data(path=MATH500_PATH, split="train",
                             max_samples=n, start_index=start_index)
    tok = AutoTokenizer.from_pretrained(model_id)

    items = []
    for ex in rows:
        prompt_str = tok.apply_chat_template(ex["messages"], tokenize=False,
                                             add_generation_prompt=True)
        items.append({"prompt": prompt_str, "example": ex})
    return items


if __name__ == "__main__":
    items = get_math500_prompts(n=5)
    for i, it in enumerate(items):
        print(f"--- prompt {i} (len={len(it['prompt'])} chars) ---")
        print(it["prompt"][:400], "..." if len(it["prompt"]) > 400 else "")
        print()
