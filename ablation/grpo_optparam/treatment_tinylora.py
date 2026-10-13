
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from src.tinylora import TinyLoRAModule, TinyLoRAModel
from ablation.optimal_parameterization_of_tinylora.treatments import (
    make_uv,
    make_s,
    make_p,
)

TREATMENT_SPECS = {
    "uniform_mean_s": ("svd_prior", "diag_uniform_mean", "random_gauss"),
    "rand_orth_uv": ("orth_random", "svd_prior", "random_gauss"),
    "baseline_o1": ("svd_prior", "svd_prior", "random_gauss"),
}

class TreatmentTinyLoRAModule(TinyLoRAModule):

    def __init__(
        self,
        weight: torch.Tensor,
        rank: int,
        u: int,
        seed: int,
        uv_treatment: str,
        s_treatment: str,
        p_treatment: str,
        device=None,
    ):
        if device is None:
            device = weight.device

        base = int(seed)
        uv_gen = torch.Generator().manual_seed(base)
        s_gen = torch.Generator().manual_seed(base + 0xA1A1A1)
        p_gen = torch.Generator().manual_seed(base + 0xC0FFEE)

        Wf = weight.detach().to(torch.float32).cpu()
        _U_full, S_full, _Vt_full = torch.linalg.svd(Wf, full_matrices=False)

        U_cpu, Vt_cpu = make_uv(weight, rank, uv_treatment, gen=uv_gen)
        S_cpu = make_s(S_full, rank, s_treatment, gen=s_gen)
        P_cpu = make_p(p_treatment, u, rank, gen=p_gen)

        self.U = U_cpu.to(device)
        self.S = S_cpu.to(device)
        self.Vt = Vt_cpu.to(device)
        self.P = P_cpu.to(device)

class TreatmentTinyLoRAModel(TinyLoRAModel):

    def __init__(
        self,
        model: nn.Module,
        rank: int = 2,
        u: int = 1,
        ntie: int = 1,
        target_modules=None,
        seed: int = 42,
        treatment: str = "baseline_o1",
    ):
        if treatment not in TREATMENT_SPECS:
            raise ValueError(
                f"Unknown treatment {treatment!r}. "
                f"Choices: {sorted(TREATMENT_SPECS)}"
            )
        uv_t, s_t, p_t = TREATMENT_SPECS[treatment]
        self.treatment = treatment
        self.treatment_spec = {"uv": uv_t, "s": s_t, "p": p_t}

        nn.Module.__init__(self)
        self.model = model
        self.rank = rank
        self.u = u
        self.ntie = ntie
        self.hooks = []

        if target_modules is None:
            target_modules = self.MODULE_TYPES

        for param in self.model.parameters():
            param.requires_grad = False

        layers_by_type = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                for mtype in target_modules:
                    if mtype in name:
                        layers_by_type.setdefault(mtype, []).append((name, module))
                        break

        self.v_params = nn.ParameterDict()
        self.module_data = {}

        v_idx = 0
        for mtype, layers in layers_by_type.items():
            for layer_idx, (name, module) in enumerate(layers):
                group_idx = layer_idx // ntie
                v_key = f"{mtype}_g{group_idx}"

                if v_key not in self.v_params:
                    self.v_params[v_key] = nn.Parameter(torch.zeros(u))

                lora_module = TreatmentTinyLoRAModule(
                    weight=module.weight.data,
                    rank=rank,
                    u=u,
                    seed=seed + v_idx,
                    uv_treatment=uv_t,
                    s_treatment=s_t,
                    p_treatment=p_t,
                )
                v_idx += 1

                self.module_data[name] = (lora_module, v_key)

                hook = module.register_forward_hook(self._make_hook(name))
                self.hooks.append(hook)
