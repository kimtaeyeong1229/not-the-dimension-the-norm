
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def download_gsm8k():
    from datasets import load_dataset

    out_dir = os.path.join(DATA_DIR, "gsm8k")
    os.makedirs(out_dir, exist_ok=True)

    ds = load_dataset("openai/gsm8k", "main")

    for split in ["train", "test"]:
        data = []
        for item in ds[split]:
            answer_str = item["answer"]
            ground_truth = answer_str.split("####")[-1].strip() if "####" in answer_str else answer_str
            data.append({
                "question": item["question"],
                "answer": answer_str,
                "ground_truth": ground_truth,
            })

        path = os.path.join(out_dir, f"{split}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"GSM8K {split}: {len(data)} samples -> {path}")

def download_math500():
    from datasets import load_dataset

    out_dir = os.path.join(DATA_DIR, "math500")
    os.makedirs(out_dir, exist_ok=True)

    try:
        ds = load_dataset("HendrycksTest/MATH", split="test")
        data = []
        for item in list(ds)[:500]:
            data.append({
                "problem": item["problem"],
                "solution": item["solution"],
                "level": item.get("level", ""),
                "type": item.get("type", ""),
            })
        path = os.path.join(out_dir, "test.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"MATH-500: {len(data)} samples -> {path}")
    except Exception as e:
        print(f"Could not download MATH-500: {e}")
        print("Try: datasets.load_dataset('lighteval/MATH', 'all')")

def download_countdown():
    import random

    out_dir = os.path.join(DATA_DIR, "countdown")
    os.makedirs(out_dir, exist_ok=True)

    random.seed(42)
    data = []
    ops = ["+", "-", "*"]

    for _ in range(1000):
        nums = [random.randint(1, 25) for _ in range(4)]
        a, b, c, d = nums
        op1, op2, op3 = random.choice(ops), random.choice(ops), random.choice(ops)
        try:
            target = eval(f"(({a} {op1} {b}) {op2} {c}) {op3} {d}")
            if isinstance(target, float) and not target.is_integer():
                continue
            target = int(target)
            if 1 <= target <= 999:
                data.append({
                    "numbers": nums,
                    "target": target,
                    "ground_truth": f"(({a} {op1} {b}) {op2} {c}) {op3} {d}",
                })
        except (ZeroDivisionError, ValueError):
            continue

    path = os.path.join(out_dir, "countdown.json")
    with open(path, "w") as f:
        json.dump(data[:500], f, indent=2)
    print(f"Countdown: {min(len(data), 500)} samples -> {path}")

if __name__ == "__main__":
    import sys

    datasets = sys.argv[1:] if len(sys.argv) > 1 else ["gsm8k", "countdown"]

    for ds_name in datasets:
        print(f"\n--- Downloading {ds_name} ---")
        if ds_name == "gsm8k":
            download_gsm8k()
        elif ds_name == "math500":
            download_math500()
        elif ds_name == "countdown":
            download_countdown()
        else:
            print(f"Unknown dataset: {ds_name}")

    print("\nDone!")
