from __future__ import annotations

import re

import torch

from src.vllm_worker_extn import TinyLoRAWorkerExtension

class SelectiveTinyLoRAWorkerExtension(TinyLoRAWorkerExtension):

    _LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

    def init_selective_tinylora(
        self,
        rank: int = 2,
        u: int = 1,
        ntie: int = 10,
        seed: int = 42,
        target_modules=None,
        layer_range=None,
    ):
        self.tl_rank = rank
        self.tl_u = u
        self.tl_ntie = ntie
        self.tl_layer_range = layer_range

        if target_modules is None:
            target_modules = self.TARGET_MODULES

        model = self.model_runner.model

        layers_by_type = {}
        for name, param in model.named_parameters():
            if param.ndim != 2 or "weight" not in name:
                continue
            m = self._LAYER_RE.search(name)
            if m is None:
                continue
            layer_idx = int(m.group(1))
            if layer_range is not None:
                start, end = layer_range
                if not (start <= layer_idx <= end):
                    continue
            for mtype in target_modules:
                if mtype in name:
                    layers_by_type.setdefault(mtype, []).append(
                        (name, param, layer_idx)
                    )
                    break

        self.tl_modules = {}
        self.tl_v_groups = {}
        self._tl_applied_deltas = {}

        v_idx = 0
        for mtype in sorted(layers_by_type.keys()):
            entries = sorted(layers_by_type[mtype], key=lambda e: e[2])
            for inner_idx, (name, param, layer_idx) in enumerate(entries):
                group_idx = inner_idx // ntie
                v_key = f"{mtype}_g{group_idx}"

                if v_key not in self.tl_v_groups:
                    self.tl_v_groups[v_key] = {"u": u, "module_names": []}
                self.tl_v_groups[v_key]["module_names"].append(name)

                with torch.no_grad():
                    W = param.data.float()
                    U_full, S_full, Vt_full = torch.linalg.svd(
                        W, full_matrices=False
                    )
                    U = U_full[:, :rank].to(param.device, param.dtype)
                    S = torch.diag(S_full[:rank]).to(param.device, param.dtype)
                    Vt = Vt_full[:rank, :].to(param.device, param.dtype)

                gen = torch.Generator().manual_seed(seed + v_idx)
                P = torch.randn(u, rank, rank, generator=gen).to(
                    param.device, param.dtype
                )
                v_idx += 1

                self.tl_modules[name] = {
                    "U": U, "S": S, "Vt": Vt, "P": P,
                    "v_group": v_key,
                    "layer_idx": layer_idx,
                }

        self.tl_v_group_keys = sorted(self.tl_v_groups.keys())
        self.tl_v_dim = len(self.tl_v_group_keys) * u

        return {
            "v_dim": self.tl_v_dim,
            "v_groups": len(self.tl_v_group_keys),
            "modules": len(self.tl_modules),
            "layer_range": layer_range,
            "target_modules": list(target_modules),
            "module_names_sample": list(self.tl_modules.keys())[:8],
            "v_group_keys": list(self.tl_v_group_keys),
        }
