
import gc
import os
import torch
import numpy as np

class TinyLoRAWorkerExtension:

    # Underscore prefix: avoids a vLLM worker bug where find_unimplemented_methods raises
    # UnboundLocalError on public non-callable attributes (same pattern as the optparam extension).
    _TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

    def init_tinylora(self, rank=2, u=1, ntie=1, seed=42, target_modules=None):
        self.tl_rank = rank
        self.tl_u = u
        self.tl_ntie = ntie

        if target_modules is None:
            target_modules = self._TARGET_MODULES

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
                    self.tl_v_groups[v_key] = {"u": u, "module_names": []}

                self.tl_v_groups[v_key]["module_names"].append(name)

                with torch.no_grad():
                    W = param.data.float()
                    U_full, S_full, Vt_full = torch.linalg.svd(W, full_matrices=False)
                    U = U_full[:, :rank].to(param.device, param.dtype)
                    S = torch.diag(S_full[:rank]).to(param.device, param.dtype)
                    Vt = Vt_full[:rank, :].to(param.device, param.dtype)

                gen = torch.Generator().manual_seed(seed + v_idx)
                P = torch.randn(u, rank, rank, generator=gen).to(param.device, param.dtype)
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
        }

    def _generate_v_from_seed(self, seed, sigma):
        gen = torch.Generator().manual_seed(seed)
        epsilon = torch.randn(self.tl_v_dim, generator=gen)
        return sigma * epsilon

    def _get_v_for_group(self, v_flat, group_key):
        idx = self.tl_v_group_keys.index(group_key)
        u = self.tl_v_groups[group_key]["u"]
        return v_flat[idx * u : (idx + 1) * u]

    def _compute_delta_weight(self, module_info, v_slice):
        device = module_info["U"].device
        dtype = module_info["U"].dtype
        v_dev = v_slice.to(device, dtype)
        R = torch.einsum("i,ijk->jk", v_dev, module_info["P"])
        delta = module_info["U"] @ module_info["S"] @ R @ module_info["Vt"]
        return delta

    def tl_perturb_weights(self, seed, sigma):
        v_flat = self._generate_v_from_seed(int(seed), float(sigma))
        self._tl_applied_deltas = {}

        model = self.model_runner.model
        for name, info in self.tl_modules.items():
            v_slice = self._get_v_for_group(v_flat, info["v_group"])
            delta = self._compute_delta_weight(info, v_slice)
            self._tl_applied_deltas[name] = delta.clone()

            param = dict(model.named_parameters())[name]
            param.data.add_(delta)

        return True

    def tl_restore_weights(self, seed, sigma):
        model = self.model_runner.model
        for name, delta in self._tl_applied_deltas.items():
            param = dict(model.named_parameters())[name]
            param.data.sub_(delta)

        self._tl_applied_deltas = {}
        return True

    def fw_perturb_weights(self, seed, sigma):
        model = self.model_runner.model
        for name, p in model.named_parameters():
            gen = torch.Generator(device=p.device)
            gen.manual_seed(int(seed))
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            p.data.add_(float(sigma) * noise)
            del noise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def fw_restore_weights(self, seed, sigma):
        model = self.model_runner.model
        for name, p in model.named_parameters():
            gen = torch.Generator(device=p.device)
            gen.manual_seed(int(seed))
            noise = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen)
            p.data.add_(-float(sigma) * noise)
            del noise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def store_base_weights(self):
        self._base_weights = {}
        for name, p in self.model_runner.model.named_parameters():
            self._base_weights[name] = p.data.clone().cpu()
        return True

    def reset_to_base_weights(self):
        for name, p in self.model_runner.model.named_parameters():
            p.data.copy_(self._base_weights[name].to(p.device))
        return True

    def tl_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.tl_perturb_weights(seed, sigma)

    def fw_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.fw_perturb_weights(seed, sigma)

    def cleanup_gpu_memory(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return True

    def get_tinylora_info(self):
        return {
            "v_dim": getattr(self, "tl_v_dim", 0),
            "v_groups": len(getattr(self, "tl_v_group_keys", [])),
            "modules": len(getattr(self, "tl_modules", {})),
            "rank": getattr(self, "tl_rank", 0),
            "u": getattr(self, "tl_u", 0),
            "ntie": getattr(self, "tl_ntie", 0),
        }
