
from __future__ import annotations

import os
import statistics
import sys

import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_THIS))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.vllm_worker_extn import TinyLoRAWorkerExtension

from ablation.optimal_parameterization_of_lora_xs.treatments import (
    NATIVE_TREATMENTS_BY_ID,
    TREATMENTS_BY_ID,
    make_p,
    make_uv,
)

class LoRAXSOptParamWorkerExtension(TinyLoRAWorkerExtension):

    def init_loraxs_optparam(
        self,
        rank: int = 2,
        u: int = 1,
        ntie: int = 1,
        seed: int = 42,
        treatment_id: int = 1,
        target_modules=None,
    ):
        treatment = TREATMENTS_BY_ID[int(treatment_id)]

        self.tl_rank = rank
        self.tl_u = u
        self.tl_ntie = ntie
        self.tl_treatment_id = int(treatment_id)
        self.tl_treatment_name = treatment.name

        if target_modules is None:
            target_modules = self.TARGET_MODULES

        model = self.model_runner.model
        layers_by_type = {}

        for name, param in model.named_parameters():
            for mtype in target_modules:
                if mtype in name and "weight" in name and param.ndim == 2:
                    layers_by_type.setdefault(mtype, []).append((name, param))
                    break

        self.tl_modules = {}
        self.tl_v_groups = {}
        self._tl_applied_deltas = {}

        I_r_cpu = torch.eye(rank, dtype=torch.float32)

        v_idx = 0
        for mtype, layers in layers_by_type.items():
            for layer_idx, (name, param) in enumerate(layers):
                group_idx = layer_idx // ntie
                v_key = f"{mtype}_g{group_idx}"

                if v_key not in self.tl_v_groups:
                    self.tl_v_groups[v_key] = {"u": u, "module_names": []}
                self.tl_v_groups[v_key]["module_names"].append(name)

                base = int(seed) + v_idx
                uv_gen = torch.Generator().manual_seed(base)
                p_gen = torch.Generator().manual_seed(base + 0xC0FFEE)

                with torch.no_grad():
                    W = param.data
                U_cpu, Vt_cpu = make_uv(W, rank, treatment.uv_treatment, gen=uv_gen)

                P_cpu = make_p(treatment.p_treatment, u, rank, gen=p_gen)

                U = U_cpu.to(param.device, param.dtype)
                S = I_r_cpu.to(param.device, param.dtype)
                Vt = Vt_cpu.to(param.device, param.dtype)
                P = P_cpu.to(param.device, param.dtype)
                v_idx += 1

                self.tl_modules[name] = {
                    "U": U, "S": S, "Vt": Vt, "P": P,
                    "v_group": v_key,
                }

        self.tl_v_group_keys = sorted(self.tl_v_groups.keys())
        self.tl_v_dim = len(self.tl_v_group_keys) * u

        return {
            "v_dim": self.tl_v_dim,
            "v_groups": len(self.tl_v_group_keys),
            "modules": len(self.tl_modules),
            "treatment_id": int(treatment_id),
            "treatment_name": treatment.name,
            "uv_treatment": treatment.uv_treatment,
            "p_treatment": treatment.p_treatment,
        }

    def loraxs_compute_delta_norms(self, v_value: float = 1.0):
        norms = []
        for info in self.tl_modules.values():
            v_dev = torch.full(
                (self.tl_u,), float(v_value),
                device=info["U"].device, dtype=info["U"].dtype,
            )
            R = torch.einsum("i,ijk->jk", v_dev, info["P"])
            delta = info["U"] @ info["S"] @ R @ info["Vt"]
            norms.append(float(delta.norm().item()))
        if not norms:
            return {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
        return {
            "mean": float(statistics.fmean(norms)),
            "std": float(statistics.pstdev(norms)) if len(norms) > 1 else 0.0,
            "max": float(max(norms)),
            "min": float(min(norms)),
            "count": len(norms),
        }

    def init_loraxs_native(
        self,
        rank: int = 2,
        ntie: int = 1,
        seed: int = 42,
        treatment_id: int = 1,
        target_modules=None,
    ):
        treatment = NATIVE_TREATMENTS_BY_ID[int(treatment_id)]

        self.tl_rank = rank
        self.tl_u = rank * rank
        self.tl_ntie = ntie
        self.tl_treatment_id = int(treatment_id)
        self.tl_treatment_name = treatment.name
        self.tl_native_mode = True

        if target_modules is None:
            target_modules = self.TARGET_MODULES

        model = self.model_runner.model
        layers_by_type = {}
        for name, param in model.named_parameters():
            for mtype in target_modules:
                if mtype in name and "weight" in name and param.ndim == 2:
                    layers_by_type.setdefault(mtype, []).append((name, param))
                    break

        self.tl_modules = {}
        self.tl_v_groups = {}
        self._tl_applied_deltas = {}

        v_idx = 0
        for mtype, layers in layers_by_type.items():
            for layer_idx, (name, param) in enumerate(layers):
                group_idx = layer_idx // ntie
                v_key = f"{mtype}_g{group_idx}"

                if v_key not in self.tl_v_groups:
                    self.tl_v_groups[v_key] = {"u": rank * rank, "module_names": []}
                self.tl_v_groups[v_key]["module_names"].append(name)

                base = int(seed) + v_idx
                uv_gen = torch.Generator().manual_seed(base)

                with torch.no_grad():
                    W = param.data
                U_cpu, Vt_cpu = make_uv(W, rank, treatment.uv_treatment, gen=uv_gen)

                U = U_cpu.to(param.device, param.dtype)
                Vt = Vt_cpu.to(param.device, param.dtype)
                v_idx += 1

                self.tl_modules[name] = {"U": U, "Vt": Vt, "v_group": v_key}

        self.tl_v_group_keys = sorted(self.tl_v_groups.keys())
        self.tl_v_dim = len(self.tl_v_group_keys) * rank * rank

        return {
            "v_dim": self.tl_v_dim,
            "v_groups": len(self.tl_v_group_keys),
            "modules": len(self.tl_modules),
            "treatment_id": int(treatment_id),
            "treatment_name": treatment.name,
            "uv_treatment": treatment.uv_treatment,
            "p_treatment": None,
            "rank": rank,
            "ntie": ntie,
            "native_mode": True,
        }

    def _native_r_for_group(self, v_flat, group_key):
        idx = self.tl_v_group_keys.index(group_key)
        r = self.tl_rank
        r2 = r * r
        return v_flat[idx * r2 : (idx + 1) * r2].view(r, r)

    def loraxs_native_perturb_weights(self, seed, sigma):
        v_flat = self._generate_v_from_seed(int(seed), float(sigma))
        self._tl_applied_deltas = {}

        param_map = dict(self.model_runner.model.named_parameters())
        for name, info in self.tl_modules.items():
            R_cpu = self._native_r_for_group(v_flat, info["v_group"])
            R = R_cpu.to(info["U"].device, info["U"].dtype)
            delta = info["U"] @ R @ info["Vt"]
            self._tl_applied_deltas[name] = delta.clone()
            param_map[name].data.add_(delta)
        return True

    def loraxs_native_restore_weights(self, seed, sigma):
        param_map = dict(self.model_runner.model.named_parameters())
        for name, delta in self._tl_applied_deltas.items():
            param_map[name].data.sub_(delta)
        self._tl_applied_deltas = {}
        return True

    def loraxs_native_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.loraxs_native_perturb_weights(seed, sigma)

    def loraxs_native_compute_delta_norms(self, v_value: float = 1.0):
        norms = []
        r = self.tl_rank
        for info in self.tl_modules.values():
            R = float(v_value) * torch.eye(
                r, device=info["U"].device, dtype=info["U"].dtype
            )
            delta = info["U"] @ R @ info["Vt"]
            norms.append(float(delta.norm().item()))
        if not norms:
            return {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
        return {
            "mean": float(statistics.fmean(norms)),
            "std": float(statistics.pstdev(norms)) if len(norms) > 1 else 0.0,
            "max": float(max(norms)),
            "min": float(min(norms)),
            "count": len(norms),
        }
