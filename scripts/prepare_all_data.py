import json
import os

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def prepare_gsm8k():
    from datasets import load_dataset
    out_dir = os.path.join(DATA_DIR, "gsm8k")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, "train.parquet")):
        print("GSM8K already prepared")
        return

    ds = load_dataset("openai/gsm8k", "main")

    for split_name in ["train", "test"]:
        records = []
        for item in ds[split_name]:
            answer = item["answer"]
            gt = answer.split("####")[-1].strip().replace(",", "") if "####" in answer else answer
            records.append({
                "prompt": [{"role": "user", "content": item["question"] + "\n\nLet's think step by step and output the final answer after ####"}],
                "reward_model": {"ground_truth": gt},
            })
        df = pd.DataFrame(records)
        df.to_parquet(os.path.join(out_dir, f"{split_name}.parquet"))
        print(f"GSM8K {split_name}: {len(records)} samples -> {out_dir}/{split_name}.parquet")

def prepare_math500():
    from datasets import load_dataset
    out_dir = os.path.join(DATA_DIR, "math-500")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, "test.jsonl")):
        print("MATH-500 already prepared")
        return

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    with open(os.path.join(out_dir, "test.jsonl"), "w") as f:
        for item in ds:
            json.dump({
                "problem": item["problem"],
                "answer": item["answer"],
                "subject": item.get("subject", ""),
                "level": item.get("level", ""),
            }, f)
            f.write("\n")
    print(f"MATH-500: {len(ds)} samples -> {out_dir}/test.jsonl")

def prepare_olympiadbench():
    from datasets import load_dataset
    out_dir = os.path.join(DATA_DIR, "olympiadbench")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, "OE_TO_maths_en_COMP.parquet")):
        print("OlympiadBench already prepared")
        return

    ds = load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    df = ds.to_pandas()
    df.to_parquet(os.path.join(out_dir, "OE_TO_maths_en_COMP.parquet"))
    print(f"OlympiadBench: {len(df)} samples -> {out_dir}/OE_TO_maths_en_COMP.parquet")

def prepare_countdown():
    out_dir = os.path.join(DATA_DIR, "countdown")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, "countdown.json")):
        print("Countdown already prepared")
        return

    from datasets import load_dataset
    ds = load_dataset("erdem-erdem/countdown-game-10k", split="train")

    import re
    records = []
    for item in ds:
        conv = item.get("conversations", [])
        if len(conv) >= 1:
            text = conv[0].get("value", "")
            nums_match = re.search(r"Numbers:\s*\[([^\]]+)\]", text)
            target_match = re.search(r"Target:\s*(\d+)", text)
            if nums_match and target_match:
                numbers = [int(n.strip()) for n in nums_match.group(1).split(",")]
                target = int(target_match.group(1))
                records.append({"numbers": numbers, "target": target})
            else:
                nl_match = re.search(r"numbers?\s+([\d,\s]+(?:and\s+\d+)?)", text, re.IGNORECASE)
                tgt_match = re.search(r"(?:get|make|reach|equal|equals)\s+(\d+)", text, re.IGNORECASE)
                if nl_match and tgt_match:
                    num_str = nl_match.group(1).replace("and", ",")
                    numbers = [int(n.strip()) for n in num_str.split(",") if n.strip().isdigit()]
                    target = int(tgt_match.group(1))
                    if numbers and target:
                        records.append({"numbers": numbers, "target": target})

    with open(os.path.join(out_dir, "countdown.json"), "w") as f:
        json.dump(records, f)
    print(f"Countdown: {len(records)} samples -> {out_dir}/countdown.json")

def prepare_mbpp():
    from datasets import load_dataset
    out_dir = os.path.join(DATA_DIR, "mbpp_full")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(os.path.join(out_dir, "dataset_info.json")):
        print("MBPP already prepared")
        return

    ds = load_dataset("google-research-datasets/mbpp", "full")
    ds.save_to_disk(out_dir)
    total = sum(len(ds[s]) for s in ds)
    print(f"MBPP: {total} samples -> {out_dir}/")

if __name__ == "__main__":
    print("Preparing all benchmark datasets...")
    print(f"Data directory: {DATA_DIR}\n")

    prepare_gsm8k()
    prepare_math500()
    prepare_olympiadbench()
    prepare_countdown()
    prepare_mbpp()

    print("\nAll datasets prepared!")
