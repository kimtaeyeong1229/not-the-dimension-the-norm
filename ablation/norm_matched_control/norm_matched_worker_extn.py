"""Norm-matched control - tests whether the R2 (dense Gaussian) collapse is a scale artifact or a geometric issue.

Background
----
R2 in paper Table 8 (= W + vMP, M dense Gaussian) collapses to .004. We attribute this to
loss of norm control - an orthogonal frame ties ||dW||_F to W's own top-r singular values
and keeps it independent of layer size (size exponent -0.22), while a dense Gaussian grows as sqrt(mn)
(+0.55).

An obvious objection follows - "if ||dW|| is matched, does R2 recover too?"
That is, is the collapse due to geometry, or simply a poorly chosen sigma?

Three variants
------
  NM0 : no normalization      = reproduces the original R2 (control baseline)
  NM1 : global scalar          same alpha for every module. Matches only the mean rho_F.
                              -> size dependence (+0.55) remains.
  NM2 : per-module             matches each ||dW_m|| to the orthogonal frame value.
                              -> size dependence is removed as well.

Interpretation
----
  NM1 collapses & NM2 recovers -> the cause is "size dependence". Norm-control claim holds.
  NM1 and NM2 both collapse  -> orthogonality itself is needed beyond norm control. Strongest geometric claim.
  NM1 already recovers       -> the collapse is a global scale artifact. Our claim reduces to "normalization".

The target norm is the ||dW||_F that the same module's TinyLoRA frame (U S (vP) V^T) gives at |v|=1.
"""

import torch


class NormMatchedWorkerExtension:

    _TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "up_proj", "down_proj", "gate_proj"]

    def _nm_collect(self, target_modules):
        if target_modules is None:
            target_modules = self._TARGET_MODULES
        out = {}
        for name, param in self.model_runner.model.named_parameters():
            for mt in target_modules:
                if mt in name and "weight" in name and param.ndim == 2:
                    out.setdefault(mt, []).append((name, param))
                    break
        return out

    def init_norm_matched(self, mode="none", rank=2, ntie=10, seed=42,
                          target_modules=None, map_type="mp"):
        """mode - none | global | per_module / map_type - mp(M@P) | m(M only, R3)"""
        self.nm_mode = mode
        self.nm_map_type = map_type
        self.nm_seed = seed
        layers = self._nm_collect(target_modules)

        self.nm_modules = {}
        self.nm_groups = {}
        self._nm_deltas = {}
        ref_norms, mp_norms = [], []

        v_idx = 0
        for mtype, lst in layers.items():
            for li, (name, param) in enumerate(lst):
                v_key = f"{mtype}_g{li // ntie}"
                self.nm_groups.setdefault(v_key, []).append(name)
                m, n = param.shape
                with torch.no_grad():
                    # dense Gaussian map (same construction as R2)
                    gM = torch.Generator().manual_seed(int(seed) + v_idx * 2)
                    if map_type == "m":
                        MP = torch.randn(m, n, generator=gM).to(param.device, torch.float32)
                    else:
                        gP = torch.Generator().manual_seed(int(seed) + v_idx * 2 + 1)
                        M = torch.randn(m, n, generator=gM)
                        P = torch.randn(n, n, generator=gP)
                        MP = (M @ P).to(param.device, torch.float32)
                        del M, P

                    # target - ||dW||_F of the same module's orthogonal frame at |v|=1
                    W = param.data.float()
                    U, S, Vt = torch.linalg.svd(W, full_matrices=False)
                    ref = (U[:, :rank] @ torch.diag(S[:rank]) @ Vt[:rank, :])
                    ref_n = float(ref.norm())
                    mp_n = float(MP.norm())
                    del U, S, Vt, ref, W

                self.nm_modules[name] = {
                    "MP": MP.to(param.dtype), "v_group": v_key,
                    "ref_norm": ref_n, "mp_norm": mp_n,
                }
                ref_norms.append(ref_n); mp_norms.append(mp_n)
                v_idx += 1

        self.nm_keys = sorted(self.nm_groups.keys())
        self.nm_v_dim = len(self.nm_keys)

        # determine scale factors
        if mode == "global":
            alpha = (sum(ref_norms) / len(ref_norms)) / (sum(mp_norms) / len(mp_norms))
            for info in self.nm_modules.values():
                info["alpha"] = alpha
        elif mode == "per_module":
            for info in self.nm_modules.values():
                info["alpha"] = info["ref_norm"] / max(info["mp_norm"], 1e-12)
        else:
            for info in self.nm_modules.values():
                info["alpha"] = 1.0

        return {
            "mode": mode,
            "v_dim": self.nm_v_dim,
            "modules": len(self.nm_modules),
            "mean_ref_norm": sum(ref_norms) / len(ref_norms),
            "mean_mp_norm": sum(mp_norms) / len(mp_norms),
            "alpha_example": next(iter(self.nm_modules.values()))["alpha"],
        }

    def nm_perturb_weights(self, seed, sigma):
        gen = torch.Generator().manual_seed(int(seed))
        v = float(sigma) * torch.randn(self.nm_v_dim, generator=gen)
        idx = {k: i for i, k in enumerate(self.nm_keys)}
        self._nm_deltas = {}
        pm = dict(self.model_runner.model.named_parameters())
        for name, info in self.nm_modules.items():
            s = v[idx[info["v_group"]]] * info["alpha"]
            delta = s.to(info["MP"].device, info["MP"].dtype) * info["MP"]
            self._nm_deltas[name] = delta.clone()
            pm[name].data.add_(delta)
        return True

    def nm_restore_weights(self, seed, sigma):
        pm = dict(self.model_runner.model.named_parameters())
        for name, delta in self._nm_deltas.items():
            pm[name].data.sub_(delta)
        self._nm_deltas = {}
        return True

    def get_nm_info(self):
        return {
            "mode": getattr(self, "nm_mode", None),
            "v_dim": getattr(self, "nm_v_dim", 0),
            "modules": len(getattr(self, "nm_modules", {})),
        }
