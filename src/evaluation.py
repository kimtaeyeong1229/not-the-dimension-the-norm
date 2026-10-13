
import re
import torch
from typing import Optional

def extract_gsm8k_answer(text: str) -> Optional[str]:
    matches = re.findall(r"####\s*([\-\d\.\,]+)", text)
    if matches:
        return matches[-1].replace(",", "").strip()

    matches = re.findall(r"([\-]?\d[\d\,]*\.?\d*)", text)
    if matches:
        return matches[-1].replace(",", "").strip()

    return None

def extract_boxed_answer(text: str) -> Optional[str]:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if matches:
        return matches[-1].strip()
    return None

def extract_countdown_answer(text: str) -> Optional[str]:
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return None

def evaluate_countdown_formula(formula: str, target: int, numbers: list) -> bool:
    try:
        result = eval(formula)
        if abs(result - target) < 1e-6:
            used = re.findall(r"\d+", formula)
            used_ints = sorted([int(x) for x in used])
            available = sorted(numbers)
            return used_ints == available
    except Exception:
        pass
    return False

class GSM8KEvaluator:

    def __init__(self, tokenizer, max_new_tokens=256):
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens

    def _get_device(self, model):
        m = model.model if hasattr(model, 'model') else model
        return next(m.parameters()).device

    def generate_answer(self, model, prompt_text: str) -> str:
        if hasattr(self.tokenizer, 'apply_chat_template'):
            messages = [{"role": "user", "content": prompt_text}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt_text

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        device = self._get_device(model)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def evaluate_single(self, model, sample: dict) -> float:
        prompt = sample["question"]
        ground_truth = sample["answer"]

        response = self.generate_answer(model, prompt)
        predicted = extract_gsm8k_answer(response)
        expected = extract_gsm8k_answer(ground_truth)

        if predicted is not None and expected is not None:
            try:
                return 1.0 if float(predicted) == float(expected) else 0.0
            except ValueError:
                return 1.0 if predicted == expected else 0.0
        return 0.0

    def evaluate_batch(self, model, dataset: list) -> float:
        if not dataset:
            return 0.0
        correct = sum(self.evaluate_single(model, s) for s in dataset)
        return correct / len(dataset)

    def extract_answer_for_voting(self, model, sample: dict) -> str:
        prompt = sample["question"]
        response = self.generate_answer(model, prompt)
        answer = extract_gsm8k_answer(response)
        return answer if answer is not None else ""

def make_evaluate_fn(evaluator):
    def evaluate_fn(model, eval_data):
        return evaluator.evaluate_batch(model, eval_data)
    return evaluate_fn

def make_extract_answer_fn(evaluator):
    def extract_answer_fn(model, sample):
        return evaluator.extract_answer_for_voting(model, sample)
    return extract_answer_fn
