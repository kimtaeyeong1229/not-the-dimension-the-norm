"""vLLM worker extension entry point. Extends by inheritance only, without modifying src/."""
from src.vllm_worker_extn import TinyLoRAWorkerExtension
from ablation.norm_matched_control.norm_matched_worker_extn import NormMatchedWorkerExtension


class NMWorker(NormMatchedWorkerExtension, TinyLoRAWorkerExtension):
    """store_base_weights / reset_to_base_weights are inherited from the parent (TinyLoRA)."""
    pass
