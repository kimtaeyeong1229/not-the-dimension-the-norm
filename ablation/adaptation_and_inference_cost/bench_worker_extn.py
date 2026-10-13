
"""Worker extension for efficiency cost measurement.

Only **subclasses** the original `TinyLoRAWorkerExtension`. The original paths (init_tinylora /
tl_perturb_weights / fw_perturb_weights ...) are not modified, so experiment reproducibility
is preserved; this only adds instrumentation RPCs.

Instrumented items:
  - One-time SVD init cost       -> time_init_tinylora / svd_breakdown
  - Perturb/restore wall-clock   -> time_perturb
  - Peak GPU memory              -> reset_peak_mem / get_mem_stats
  - Search dimension (v_dim vs #params) -> count_params
"""

import os
import sys
import time

import torch

# The vLLM worker process imports this module by its class path string, so src/ may
# not be on sys.path. Add it directly so the parent class can be found.
_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vllm_worker_extn import TinyLoRAWorkerExtension


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class BenchWorkerExtension(TinyLoRAWorkerExtension):

    # ---------------- Search dimension ----------------

    def count_params(self, target_modules=None):
        """Total parameter count and parameter count of the TinyLoRA target modules.

        FW-RandOpt search dimension = total parameter count; Subspace search dimension = v_dim.
        """
        if target_modules is None:
            target_modules = self._TARGET_MODULES

        model = self.model_runner.model
        total = 0
        target = 0
        n_target_mat = 0
        shapes = []
        for name, p in model.named_parameters():
            total += p.numel()
            if p.ndim == 2 and any(m in name for m in target_modules):
                target += p.numel()
                n_target_mat += 1
                shapes.append([name, list(p.shape)])
        return {
            "total_params": int(total),
            "target_module_params": int(target),
            "n_target_matrices": int(n_target_mat),
            "target_shapes": shapes,
            "dtype": str(next(model.parameters()).dtype),
        }

    # ---------------- SVD init cost ----------------

    def time_init_tinylora(self, rank=2, u=1, ntie=1, seed=42, target_modules=None):
        """Calls the original init_tinylora as is and measures the total wall-clock.

        This is the authoritative number for the 'one-time init cost' reported in the paper
        (includes SVD + P generation + tensor transfers).
        """
        _sync()
        t0 = time.perf_counter()
        info = super().init_tinylora(
            rank=rank, u=u, ntie=ntie, seed=seed, target_modules=target_modules
        )
        _sync()
        elapsed = time.perf_counter() - t0
        info = dict(info)
        info["init_wall_clock_sec"] = elapsed
        return info

    def svd_breakdown(self, rank=2, target_modules=None):
        """Measures only the pure SVD part of the init cost, broken down per layer.

        Does not duplicate the init logic; reruns only torch.linalg.svd on the same
        target matrices to isolate that component (= to explain the breakdown of total init time).
        """
        if target_modules is None:
            target_modules = self._TARGET_MODULES

        model = self.model_runner.model
        per_layer = []
        total = 0.0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.ndim != 2 or not any(m in name for m in target_modules):
                    continue
                W = param.data.float()
                _sync()
                t0 = time.perf_counter()
                torch.linalg.svd(W, full_matrices=False)
                _sync()
                dt = time.perf_counter() - t0
                total += dt
                per_layer.append(
                    {"name": name, "shape": list(param.shape), "svd_sec": dt}
                )
                del W
        return {
            "svd_total_sec": total,
            "n_layers": len(per_layer),
            "svd_mean_sec": (total / len(per_layer)) if per_layer else 0.0,
            "per_layer": per_layer,
        }

    # ---------------- Perturbation cost ----------------

    def time_perturb(self, method, seed, sigma, repeats=3):
        """Wall-clock of one perturb / restore pair (the 'weight update' part of a search step).

        method: 'tl' | 'fw'
        """
        perturb = getattr(self, f"{method}_perturb_weights")
        restore = getattr(self, f"{method}_restore_weights")

        # warm-up (removes CUDA kernel compile/cache effects)
        perturb(seed, sigma)
        restore(seed, sigma)
        _sync()

        p_times, r_times = [], []
        for _ in range(int(repeats)):
            _sync()
            t0 = time.perf_counter()
            perturb(seed, sigma)
            _sync()
            p_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            restore(seed, sigma)
            _sync()
            r_times.append(time.perf_counter() - t0)

        n = len(p_times)
        return {
            "method": method,
            "repeats": n,
            "perturb_mean_sec": sum(p_times) / n,
            "perturb_min_sec": min(p_times),
            "restore_mean_sec": sum(r_times) / n,
            "restore_min_sec": min(r_times),
            "perturb_times": p_times,
            "restore_times": r_times,
        }

    # ---------------- Memory ----------------

    def reset_peak_mem(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return True

    def get_mem_stats(self):
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info()
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "device_free_bytes": int(free),
            "device_total_bytes": int(total),
        }
