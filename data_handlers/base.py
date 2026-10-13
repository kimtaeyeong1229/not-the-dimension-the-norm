from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np

class DatasetHandler(ABC):

    name: str
    default_train_path: str
    default_test_path: str
    default_max_tokens: int = 1024

    @abstractmethod
    def load_data(
        self,
        path: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        start_index: int = 0,
    ) -> List[Dict]:
        pass

    @abstractmethod
    def compute_reward(self, response: str, ground_truth) -> float:
        pass

    @abstractmethod
    def extract_answer(self, response: str) -> str:
        pass

    def format_answer_for_check(self, answer: str) -> str:
        return answer

    def extract_answer_for_voting(self, response: str) -> str:
        return self.extract_answer(response)

    def get_target_for_comparison(self, ground_truth) -> str:
        return str(ground_truth)

    def is_answer_correct(self, response: str, ground_truth) -> bool:
        return self.compute_reward(response, ground_truth) > 0

    def postprocess_outputs(self, outputs, task_datas) -> float:
        rewards = []
        for output, data in zip(outputs, task_datas):
            response = output.outputs[0].text
            ground_truth = data.get("ground_truth")
            if ground_truth is None:
                rewards.append(0.0)
            else:
                rewards.append(float(self.compute_reward(response, ground_truth)))
        return float(np.mean(rewards))
