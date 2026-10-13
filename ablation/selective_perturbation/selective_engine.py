from __future__ import annotations

import os

import ray

from src.vllm_engine import TinyLoRALLM

WORKER_EXTENSION_CLS = (
    "ablation.selective_perturbation."
    "selective_worker_extn.SelectiveTinyLoRAWorkerExtension"
)

def launch_selective_engines(
    num_engines: int,
    model_name: str,
    precision: str = "bfloat16",
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    cuda_devices: str = None,
):
    if cuda_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    cluster = ray.cluster_resources()
    available_gpus = int(cluster.get("GPU", 0))

    if num_engines > available_gpus and tensor_parallel_size == 1:
        gpu_per_engine = available_gpus / num_engines
        print(
            f"Multi-engine on {available_gpus} GPU(s): "
            f"{num_engines} engines × {gpu_per_engine:.2f} GPU each"
        )
    else:
        gpu_per_engine = tensor_parallel_size
        required_gpus = num_engines * tensor_parallel_size
        if available_gpus < required_gpus:
            num_engines = available_gpus // tensor_parallel_size
            print(
                f"WARNING: reducing num_engines to {num_engines} "
                f"(only {available_gpus} GPUs)"
            )

    if num_engines == 0:
        raise RuntimeError(
            f"No GPUs available (need at least {tensor_parallel_size})"
        )

    print(f"Launching {num_engines} vLLM engines for {model_name}...")

    engines = []
    for i in range(num_engines):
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
        engine = ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(
            **engine_kwargs,
        )
        engines.append(engine)
        print(f"  Engine {i} created")

    ray.get([
        e.collective_rpc.remote("store_base_weights", args=())
        for e in engines
    ])
    print(f"All {num_engines} engines ready")

    return engines

def init_selective_tinylora_on_engines(
    engines,
    rank: int = 2,
    u: int = 1,
    ntie: int = 10,
    seed: int = 42,
    target_modules=None,
    layer_range=None,
):
    results = ray.get([
        e.collective_rpc.remote(
            "init_selective_tinylora",
            args=(rank, u, ntie, seed, target_modules, layer_range),
        )
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    print(
        f"Selective TinyLoRA initialized: v_dim={info['v_dim']}, "
        f"v_groups={info['v_groups']}, modules={info['modules']}, "
        f"layer_range={info['layer_range']}, "
        f"target_modules={info['target_modules']}"
    )
    return info
