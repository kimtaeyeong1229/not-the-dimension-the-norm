
from __future__ import annotations

import os
import sys

import ray

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_THIS))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.vllm_engine import TinyLoRALLM

WORKER_EXT_PATH = (
    "ablation.optimal_parameterization_of_lora_xs."
    "vllm_worker_extn_loraxs.LoRAXSOptParamWorkerExtension"
)

def launch_engines_loraxs(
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
        print(f"Multi-engine on {available_gpus} GPU(s): "
              f"{num_engines} engines × {gpu_per_engine:.2f} GPU each")
    else:
        gpu_per_engine = tensor_parallel_size
        required_gpus = num_engines * tensor_parallel_size
        if available_gpus < required_gpus:
            num_engines = available_gpus // tensor_parallel_size
            print(f"WARNING: reducing num_engines to {num_engines} "
                  f"(only {available_gpus} GPUs)")

    if num_engines == 0:
        raise RuntimeError(
            f"No GPUs available (need at least {tensor_parallel_size})"
        )

    print(f"[LoRA-XS OptParam] Launching {num_engines} vLLM engines for {model_name}...")

    num_gpu_blocks_override = int(os.environ.get("VLLM_NUM_GPU_BLOCKS", "0")) or None

    engines = []
    for i in range(num_engines):
        engine_kwargs = dict(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            worker_extension_cls=WORKER_EXT_PATH,
            dtype=precision,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            disable_log_stats=True,
        )
        if num_gpu_blocks_override is not None:
            engine_kwargs["num_gpu_blocks_override"] = num_gpu_blocks_override
        if tensor_parallel_size > 1:
            engine_kwargs["distributed_executor_backend"] = "ray"
        engine = ray.remote(num_gpus=gpu_per_engine)(TinyLoRALLM).remote(
            **engine_kwargs,
        )
        ray.get(engine.collective_rpc.remote("store_base_weights", args=()))
        engines.append(engine)
        print(f"  Engine {i} created and ready")

    print(f"[LoRA-XS OptParam] All {num_engines} engines ready")

    return engines

def init_loraxs_optparam_on_engines(
    engines,
    rank: int = 2,
    u: int = 1,
    ntie: int = 1,
    seed: int = 42,
    treatment_id: int = 1,
    target_modules=None,
):
    results = ray.get([
        e.collective_rpc.remote(
            "init_loraxs_optparam",
            args=(rank, u, ntie, seed, treatment_id, target_modules),
        )
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    print(
        f"[LoRA-XS OptParam] Initialized id={info['treatment_id']} "
        f"name={info['treatment_name']}: "
        f"(uv={info['uv_treatment']}, P={info['p_treatment']}); "
        f"v_dim={info['v_dim']}, v_groups={info['v_groups']}, "
        f"modules={info['modules']}"
    )
    return info

def get_delta_norms_on_engines(engines, v_value: float = 1.0):
    results = ray.get([
        e.collective_rpc.remote("loraxs_compute_delta_norms", args=(v_value,))
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    return info

def init_loraxs_native_on_engines(
    engines,
    rank: int = 2,
    ntie: int = 1,
    seed: int = 42,
    treatment_id: int = 1,
    target_modules=None,
):
    results = ray.get([
        e.collective_rpc.remote(
            "init_loraxs_native",
            args=(rank, ntie, seed, treatment_id, target_modules),
        )
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    print(
        f"[LoRA-XS Native] Initialized id={info['treatment_id']} "
        f"name={info['treatment_name']} (uv={info['uv_treatment']}, P=none); "
        f"v_dim={info['v_dim']}, v_groups={info['v_groups']}, "
        f"modules={info['modules']}, rank={info['rank']}, ntie={info['ntie']}"
    )
    return info

def get_native_delta_norms_on_engines(engines, v_value: float = 1.0):
    results = ray.get([
        e.collective_rpc.remote("loraxs_native_compute_delta_norms", args=(v_value,))
        for e in engines
    ])
    info = results[0]
    if isinstance(info, list):
        info = info[0]
    return info

def cleanup_engines_loraxs(engines):
    for e in engines:
        try:
            ray.kill(e)
        except Exception:
            pass
    ray.shutdown()
