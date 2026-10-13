from typing import Dict, List, Optional

from utils.reward_score import mbpp as mbpp_reward

from .base import DatasetHandler

SYSTEM_MESSAGE = (
    "You are a Python programming assistant. Write clean, correct Python code to solve the given problem."
)

USER_TEMPLATE = (
    "{text}\n\n"
    "Your code should pass these tests:\n{tests}\n\n"
    "Think through your solution in <think> </think> tags.\n"
    "Return your final Python code in <answer> </answer> tags, e.g.:\n"
    "<answer>\ndef solution(x):\n    return x + 1\n</answer>"
)

class MBPPHandler(DatasetHandler):

    name = "mbpp"
    default_train_path = "google-research-datasets/mbpp"
    default_test_path = "google-research-datasets/mbpp"
    default_max_tokens = 2048

    def load_data(
        self,
        path: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        start_index: int = 0,
    ) -> List[Dict]:
        from datasets import load_dataset, load_from_disk
        import os
        
        if os.path.isdir(path):
            ds = load_from_disk(path)
        else:
            ds = load_dataset(path, "full")
        
        all_items = []
        for split_name in ["train", "validation", "test"]:
            if split_name in ds:
                all_items.extend(ds[split_name])
        
        total_needed = min(len(all_items), max_samples) if max_samples else len(all_items)
        
        task_datas = []
        for idx in range(total_needed):
            item = all_items[idx]
            text = item["text"]
            code = item["code"]
            test_list = item["test_list"]
            test_setup_code = item.get("test_setup_code", "")
            
            tests_str = "\n".join(test_list[:3])
            
            task_datas.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": USER_TEMPLATE.format(text=text, tests=tests_str)}
                ],
                "ground_truth": {
                    "code": code,
                    "test_list": test_list,
                    "test_setup_code": test_setup_code,
                },
                "task_id": item["task_id"],
            })
        
        return task_datas

    def compute_reward(self, response: str, ground_truth: dict) -> float:
        code = self.extract_answer(response)
        return mbpp_reward.compute_score(code, ground_truth)

    def extract_answer(self, response: str) -> str:
        return mbpp_reward.extract_answer(response)

    def extract_answer_for_voting(self, response: str) -> str:
        return self.extract_answer(response)

    def is_answer_correct(self, response: str, ground_truth: dict) -> bool:
        return self.compute_reward(response, ground_truth) > 0

    def is_voted_answer_correct(self, voted_answer: str, ground_truth: dict) -> bool:
        if not voted_answer:
            return False
        return mbpp_reward.compute_score(voted_answer, ground_truth) > 0

    def format_answer_for_check(self, answer: str) -> str:
        return f"<answer>\n{answer}\n</answer>"
