
import torch
import torch.nn as nn
from typing import Optional

class TinyLoRAModule:

    def __init__(self, weight: torch.Tensor, rank: int, u: int, seed: int, device=None):
        if device is None:
            device = weight.device

        U_full, S_full, Vt_full = torch.linalg.svd(weight.float(), full_matrices=False)
        self.U = U_full[:, :rank].to(device)
        self.S = torch.diag(S_full[:rank]).to(device)
        self.Vt = Vt_full[:rank, :].to(device)

        gen = torch.Generator().manual_seed(seed)
        self.P = torch.randn(u, rank, rank, generator=gen).to(device)

    def get_delta_weight(self, v: torch.Tensor) -> torch.Tensor:
        R = torch.einsum("i,ijk->jk", v, self.P)
        return self.U @ self.S @ R @ self.Vt

class TinyLoRAModel(nn.Module):

    MODULE_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

    def __init__(
        self,
        model: nn.Module,
        rank: int = 2,
        u: int = 1,
        ntie: int = 1,
        target_modules: Optional[list] = None,
        seed: int = 42,
    ):
        super().__init__()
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

                lora_module = TinyLoRAModule(
                    weight=module.weight.data,
                    rank=rank,
                    u=u,
                    seed=seed + v_idx,
                )
                v_idx += 1

                self.module_data[name] = (lora_module, v_key)

                hook = module.register_forward_hook(
                    self._make_hook(name)
                )
                self.hooks.append(hook)

    def _make_hook(self, module_name):
        def hook_fn(module, input, output):
            lora_mod, v_key = self.module_data[module_name]
            v = self.v_params[v_key]
            delta_w = lora_mod.get_delta_weight(v)
            return output + input[0] @ delta_w.t()
        return hook_fn

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def total_trainable_params(self) -> int:
        return sum(p.numel() for p in self.v_params.values())

    def get_v_vector(self) -> torch.Tensor:
        return torch.cat([
            self.v_params[k].data.clone()
            for k in sorted(self.v_params.keys())
        ])

    def set_v_vector(self, v_values: torch.Tensor):
        offset = 0
        for k in sorted(self.v_params.keys()):
            p = self.v_params[k]
            size = p.numel()
            p.data.copy_(v_values[offset:offset + size])
            offset += size

    def get_total_v_dim(self) -> int:
        return sum(p.numel() for p in self.v_params.values())

    def get_v_param_info(self) -> dict:
        info = {}
        for k in sorted(self.v_params.keys()):
            modules_using = [
                name for name, (_, vk) in self.module_data.items() if vk == k
            ]
            info[k] = {
                "dim": self.v_params[k].numel(),
                "modules": modules_using,
                "num_modules": len(modules_using),
            }
        return info

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
