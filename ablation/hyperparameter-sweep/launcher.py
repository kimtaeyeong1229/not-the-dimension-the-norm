
import os
from typing import List, Optional

import ray

from vllm_engine import TinyLoRALLM

WORKER_EXTENSION_CLS = "src.vllm_worker_extn.TinyLoRAWorkerExtension"

def launch_engines_safe(
    num_engines: int,
    model_name: str,
    precision: str = "bfloat16",
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    cuda_devices: Optional[str] = None,
    num_gpu_blocks_override: Optional[int] = None,
    log=None,
) -> List:
    info = log.info if log else print

    if cuda_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices

    if not ray.is_initialized():
        workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        src_dir = os.path.join(workspace, "src")
        prev = os.environ.get("PYTHONPATH", "")
        new_pp = ":".join(p for p in (workspace, src_dir, prev) if p)
        ray.init(
            ignore_reinit_error=True,
            runtime_env={"env_vars": {"PYTHONPATH": new_pp}},
        )
        os.environ["PYTHONPATH"] = new_pp

    cluster = ray.cluster_resources()
    available_gpus = int(cluster.get("GPU", 0))

    if num_engines > available_gpus and tensor_parallel_size == 1:
        gpu_per_engine = available_gpus / num_engines
        info(
            f"[launcher] Multi-engine on {available_gpus} GPU(s): "
            f"{num_engines} engines × {gpu_per_engine:.3f} GPU each"
        )
    else:
        gpu_per_engine = tensor_parallel_size
        required = num_engines * tensor_parallel_size
        if available_gpus < required:
            num_engines = available_gpus // tensor_parallel_size
            info(
                f"[launcher] WARNING: reducing num_engines to {num_engines} "
                f"(only {available_gpus} GPUs available)"
            )

    if num_engines == 0:
        raise RuntimeError(
            f"No GPUs available (need at least {tensor_parallel_size})"
        )

    info(
        f"[launcher] Launching {num_engines} vLLM engine(s) for {model_name} "
        f"(gpu_mem={gpu_memory_utilization}, "
        f"num_gpu_blocks_override={num_gpu_blocks_override})"
    )

    engine_kwargs = dict(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        worker_extension_cls=WORKER_EXTENSION_CLS,
        dtype=precision,
        enforce_eager=True,
        gpu_memory_utilization=gpu_memory_utilization,
        disable_log_stats=True,
    )
    if tensor_parallel_size > 1:
        engine_kwargs["distributed_executor_backend"] = "ray"
    if num_gpu_blocks_override is not None and num_gpu_blocks_override > 0:
        engine_kwargs["num_gpu_blocks_override"] = int(num_gpu_blocks_override)

    engines = []
    for i in range(num_engines):
        engine = ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(
            **engine_kwargs,
        )
        ray.get(engine.collective_rpc.remote("store_base_weights", args=()))
        engines.append(engine)
        info(f"[launcher]   Engine {i} ready")

    info(f"[launcher] All {num_engines} engines initialized (serial)")
    return engines

def cleanup_engines_safe(engines):
    for e in engines:
        try:
            ray.kill(e)
        except Exception:
            pass
    try:
        ray.shutdown()
    except Exception:
        pass
