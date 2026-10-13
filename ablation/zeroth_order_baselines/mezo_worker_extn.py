
"""Worker extension for the MeZO (zeroth-order) comparison.

Comparing with zeroth-order estimators such as MeZO requires **a path that applies
an arbitrary v vector**. The existing `tl_perturb_weights(seed, sigma)` generates
v from a seed, so it cannot load the v that MeZO has updated
over its steps.

Does not modify `src/vllm_worker_extn.py`; adds two methods via subclassing:
  tl_apply_v(v_list)     — apply an arbitrary v (stores the delta)
  tl_restore_v()         — revert the stored delta

Delta computation and group slicing reuse the parent's `_compute_delta_weight` / `_get_v_for_group`
as is, which guarantees **the same subspace parameterization** as Subspace.
"""

import os
import sys

import torch

# The vLLM worker process imports this module by its class path string, so add src/ to sys.path.
_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from vllm_worker_extn import TinyLoRAWorkerExtension


class MeZOWorkerExtension(TinyLoRAWorkerExtension):

    def tl_apply_v(self, v_list):
        """Applies an arbitrary v (length tl_v_dim) to the current weights."""
        v_flat = torch.tensor(list(v_list), dtype=torch.float32)
        if v_flat.numel() != self.tl_v_dim:
            raise ValueError(
                f"v length mismatch: {v_flat.numel()} != v_dim {self.tl_v_dim}")

        self._mezo_deltas = {}
        model = self.model_runner.model
        params = dict(model.named_parameters())
        for name, info in self.tl_modules.items():
            v_slice = self._get_v_for_group(v_flat, info["v_group"])
            delta = self._compute_delta_weight(info, v_slice)
            self._mezo_deltas[name] = delta.clone()
            params[name].data.add_(delta)
        return True

    def tl_restore_v(self):
        """Reverts the delta applied by `tl_apply_v`."""
        model = self.model_runner.model
        params = dict(model.named_parameters())
        for name, delta in getattr(self, "_mezo_deltas", {}).items():
            params[name].data.sub_(delta)
        self._mezo_deltas = {}
        return True

    def get_v_dim(self):
        return int(self.tl_v_dim)
