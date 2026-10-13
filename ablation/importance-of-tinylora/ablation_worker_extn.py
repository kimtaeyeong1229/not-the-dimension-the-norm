
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import torch
from vllm_worker_extn import TinyLoRAWorkerExtension

class AblationWorkerExtension(TinyLoRAWorkerExtension):

    def _collect_layers_by_type(self, target_modules):
        if target_modules is None:
            target_modules = self.TARGET_MODULES
        model = self.model_runner.model
        layers_by_type = {}
        for name, param in model.named_parameters():
            for mtype in target_modules:
                if mtype in name and "weight" in name and param.ndim == 2:
                    layers_by_type.setdefault(mtype, []).append((name, param))
                    break
        return layers_by_type

    @staticmethod
    def _group_iter(layers_by_type, ntie):
        for mtype, layers in layers_by_type.items():
            for layer_idx, (name, param) in enumerate(layers):
                group_idx = layer_idx // ntie
                yield mtype, layer_idx, f"{mtype}_g{group_idx}", name, param

    def init_r2(self, rank=2, ntie=10, seed=42, target_modules=None):
        self.r2_rank = rank
        self.r2_ntie = ntie
        self.r2_seed = seed

        layers_by_type = self._collect_layers_by_type(target_modules)

        self.r2_modules = {}
        self.r2_v_groups = {}
        self._r2_applied_deltas = {}

        for mtype, layer_idx, v_key, name, param in self._group_iter(layers_by_type, ntie):
            self.r2_v_groups.setdefault(v_key, {"module_names": []})["module_names"].append(name)
            with torch.no_grad():
                W = param.data.float()
                U_full, S_full, Vt_full = torch.linalg.svd(W, full_matrices=False)
                U  = U_full[:, :rank]
                S  = torch.diag(S_full[:rank])
                Vt = Vt_full[:rank, :]
                USV = (U @ S @ Vt).to(param.device, param.dtype)
            self.r2_modules[name] = {"USV": USV, "v_group": v_key}

        self.r2_v_group_keys = sorted(self.r2_v_groups.keys())
        self.r2_v_dim = len(self.r2_v_group_keys)
        return {
            "v_dim": self.r2_v_dim,
            "v_groups": len(self.r2_v_group_keys),
            "modules": len(self.r2_modules),
        }

    def _generate_r2_v(self, seed, sigma):
        gen = torch.Generator().manual_seed(int(seed))
        return float(sigma) * torch.randn(self.r2_v_dim, generator=gen)

    def r2_perturb_weights(self, seed, sigma):
        v_flat = self._generate_r2_v(seed, sigma)
        idx_of = {k: i for i, k in enumerate(self.r2_v_group_keys)}
        self._r2_applied_deltas = {}
        param_map = dict(self.model_runner.model.named_parameters())
        for name, info in self.r2_modules.items():
            v_scalar = v_flat[idx_of[info["v_group"]]]
            USV = info["USV"]
            delta = v_scalar.to(USV.device, USV.dtype) * USV
            self._r2_applied_deltas[name] = delta.clone()
            param_map[name].data.add_(delta)
        return True

    def r2_restore_weights(self, seed, sigma):
        param_map = dict(self.model_runner.model.named_parameters())
        for name, delta in self._r2_applied_deltas.items():
            param_map[name].data.sub_(delta)
        self._r2_applied_deltas = {}
        return True

    def r2_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.r2_perturb_weights(seed, sigma)

    def get_r2_info(self):
        return {
            "v_dim": getattr(self, "r2_v_dim", 0),
            "v_groups": len(getattr(self, "r2_v_group_keys", [])),
            "modules": len(getattr(self, "r2_modules", {})),
            "rank": getattr(self, "r2_rank", 0),
            "ntie": getattr(self, "r2_ntie", 0),
            "seed": getattr(self, "r2_seed", None),
        }

    def init_r3(self, ntie=10, seed=42, target_modules=None):
        self.r3_ntie = ntie
        self.r3_seed = seed

        layers_by_type = self._collect_layers_by_type(target_modules)

        self.r3_modules = {}
        self.r3_v_groups = {}
        self._r3_applied_deltas = {}

        v_idx = 0
        for mtype, layer_idx, v_key, name, param in self._group_iter(layers_by_type, ntie):
            self.r3_v_groups.setdefault(v_key, {"module_names": []})["module_names"].append(name)
            m, n = param.shape
            with torch.no_grad():
                gen_M = torch.Generator().manual_seed(int(seed) + v_idx * 2)
                gen_P = torch.Generator().manual_seed(int(seed) + v_idx * 2 + 1)
                M = torch.randn(m, n, generator=gen_M)
                P = torch.randn(n, n, generator=gen_P)
                MP = (M @ P).to(param.device, param.dtype)
                del M, P
            v_idx += 1
            self.r3_modules[name] = {"MP": MP, "v_group": v_key}

        self.r3_v_group_keys = sorted(self.r3_v_groups.keys())
        self.r3_v_dim = len(self.r3_v_group_keys)
        return {
            "v_dim": self.r3_v_dim,
            "v_groups": len(self.r3_v_group_keys),
            "modules": len(self.r3_modules),
        }

    def _generate_r3_v(self, seed, sigma):
        gen = torch.Generator().manual_seed(int(seed))
        return float(sigma) * torch.randn(self.r3_v_dim, generator=gen)

    def r3_perturb_weights(self, seed, sigma):
        v_flat = self._generate_r3_v(seed, sigma)
        idx_of = {k: i for i, k in enumerate(self.r3_v_group_keys)}
        self._r3_applied_deltas = {}
        param_map = dict(self.model_runner.model.named_parameters())
        for name, info in self.r3_modules.items():
            v_scalar = v_flat[idx_of[info["v_group"]]]
            MP = info["MP"]
            delta = v_scalar.to(MP.device, MP.dtype) * MP
            self._r3_applied_deltas[name] = delta.clone()
            param_map[name].data.add_(delta)
        return True

    def r3_restore_weights(self, seed, sigma):
        param_map = dict(self.model_runner.model.named_parameters())
        for name, delta in self._r3_applied_deltas.items():
            param_map[name].data.sub_(delta)
        self._r3_applied_deltas = {}
        return True

    def r3_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.r3_perturb_weights(seed, sigma)

    def get_r3_info(self):
        return {
            "v_dim": getattr(self, "r3_v_dim", 0),
            "v_groups": len(getattr(self, "r3_v_group_keys", [])),
            "modules": len(getattr(self, "r3_modules", {})),
            "ntie": getattr(self, "r3_ntie", 0),
            "seed": getattr(self, "r3_seed", None),
        }

    def init_r4(self, ntie=10, seed=42, target_modules=None):
        self.r4_ntie = ntie
        self.r4_seed = seed

        layers_by_type = self._collect_layers_by_type(target_modules)

        self.r4_modules = {}
        self.r4_v_groups = {}
        self._r4_applied_deltas = {}

        v_idx = 0
        for mtype, layer_idx, v_key, name, param in self._group_iter(layers_by_type, ntie):
            self.r4_v_groups.setdefault(v_key, {"module_names": []})["module_names"].append(name)
            with torch.no_grad():
                gen = torch.Generator().manual_seed(int(seed) + v_idx)
                M = torch.randn(param.shape, generator=gen).to(param.device, param.dtype)
            v_idx += 1
            self.r4_modules[name] = {"M": M, "v_group": v_key}

        self.r4_v_group_keys = sorted(self.r4_v_groups.keys())
        self.r4_v_dim = len(self.r4_v_group_keys)
        return {
            "v_dim": self.r4_v_dim,
            "v_groups": len(self.r4_v_group_keys),
            "modules": len(self.r4_modules),
        }

    def _generate_r4_v(self, seed, sigma):
        gen = torch.Generator().manual_seed(int(seed))
        return float(sigma) * torch.randn(self.r4_v_dim, generator=gen)

    def r4_perturb_weights(self, seed, sigma):
        v_flat = self._generate_r4_v(seed, sigma)
        idx_of = {k: i for i, k in enumerate(self.r4_v_group_keys)}
        self._r4_applied_deltas = {}
        param_map = dict(self.model_runner.model.named_parameters())
        for name, info in self.r4_modules.items():
            v_scalar = v_flat[idx_of[info["v_group"]]]
            M = info["M"]
            delta = v_scalar.to(M.device, M.dtype) * M
            self._r4_applied_deltas[name] = delta.clone()
            param_map[name].data.add_(delta)
        return True

    def r4_restore_weights(self, seed, sigma):
        param_map = dict(self.model_runner.model.named_parameters())
        for name, delta in self._r4_applied_deltas.items():
            param_map[name].data.sub_(delta)
        self._r4_applied_deltas = {}
        return True

    def r4_apply_perturbation_from_base(self, seed, sigma):
        self.reset_to_base_weights()
        return self.r4_perturb_weights(seed, sigma)

    def get_r4_info(self):
        return {
            "v_dim": getattr(self, "r4_v_dim", 0),
            "v_groups": len(getattr(self, "r4_v_group_keys", [])),
            "modules": len(getattr(self, "r4_modules", {})),
            "ntie": getattr(self, "r4_ntie", 0),
            "seed": getattr(self, "r4_seed", None),
        }
