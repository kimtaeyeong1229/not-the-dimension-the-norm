
import os
import time
import ray
from vllm import LLM, SamplingParams

class TinyLoRALLM(LLM):

    def __init__(self, *args, **kwargs):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        self._cached_repr = None
        super().__init__(*args, **kwargs)

def launch_engines(
    num_engines: int,
    model_name: str,
    precision: str = "bfloat16",
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    cuda_devices: str = None,
    max_model_len: int = None,
):
    if cuda_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    cluster = ray.cluster_resources()
    available_gpus = int(cluster.get("GPU", 0))

    if num_engines > available_gpus and tensor_parallel_size == 1:
        gpu_per_engine = available_gpus / num_engines
        print(f"Multi-engine on {available_gpus} GPU(s): {num_engines} engines × {gpu_per_engine:.2f} GPU each")
    else:
        gpu_per_engine = tensor_parallel_size
        required_gpus = num_engines * tensor_parallel_size
        if available_gpus < required_gpus:
            num_engines = available_gpus // tensor_parallel_size
            print(f"WARNING: reducing num_engines to {num_engines} (only {available_gpus} GPUs)")

    if num_engines == 0:
        raise RuntimeError(f"No GPUs available (need at least {tensor_parallel_size})")

    print(f"Launching {num_engines} vLLM engines for {model_name}...")

    worker_ext = "src.vllm_worker_extn.TinyLoRAWorkerExtension"

    engines = []
    for i in range(num_engines):
        engine_kwargs = dict(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            worker_extension_cls=worker_ext,
            dtype=precision,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            disable_log_stats=True,
        )
        # Running multiple engines where host RAM is the bottleneck requires lowering the per-engine CPU swap_space
        # (default 4GiB). Set it with VLLM_SWAP_SPACE_GB (default 4 = vLLM default).
        swap_gb = os.environ.get("VLLM_SWAP_SPACE_GB")
        if swap_gb is not None:
            engine_kwargs["swap_space"] = float(swap_gb)
        if max_model_len is not None:
            engine_kwargs["max_model_len"] = max_model_len
        if tensor_parallel_size > 1:
            engine_kwargs["distributed_executor_backend"] = "ray"
        engine = ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(
            **engine_kwargs,
        )
        engines.append(engine)
        print(f"  Engine {i} created")

    ray.get([e.collective_rpc.remote("store_base_weights", args=()) for e in engines])
    print(f"All {num_engines} engines ready")

    return engines

def init_tinylora_on_engines(engines, rank=2, u=1, ntie=1, seed=42, target_modules=None):
    results = ray.get([
        e.collective_rpc.remote(
            "init_tinylora",
            args=(rank, u, ntie, seed, target_modules),
        )
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    print(f"TinyLoRA initialized: v_dim={info['v_dim']}, "
          f"v_groups={info['v_groups']}, modules={info['modules']}")
    return info

def cleanup_engines(engines):
    for e in engines:
        try:
            ray.kill(e)
        except Exception:
            pass
    ray.shutdown()
