"""
HF transformers TinyLoRA — bit-exact port of src/vllm_worker_extn.py logic.

The vLLM worker matches target_modules against parameter names with substring
test + `break`-on-first-match. For LLaMA-3.1-8B vLLM has fused projections:
  - qkv_proj.weight     -> matched as "q_proj"  (first hit, "q_proj" in "qkv_proj")
  - o_proj.weight       -> "o_proj"
  - gate_up_proj.weight -> matched as "up_proj" (first hit before "gate_proj"
                                                 in target_modules order)
  - down_proj.weight    -> "down_proj"
So 4 effective module types × 32 layers = 128 modules, and with
TINYLORA_CONFIGS["tiny"]={u:1, ntie:10} the v_dim = 4 module types × 4 groups
× u=1 = 16.  Matches checkpoint log "v_dim=16, modules=128".

To replicate against HF transformers (non-fused naming) we build *virtual
fused* weights per layer:
  - q_group:  cat([q_proj.W, k_proj.W, v_proj.W], dim=0)
  - up_group: cat([gate_proj.W, up_proj.W], dim=0)
and compute SVD on the fused matrix exactly like vLLM does.  Delta-W is
applied by slicing the fused delta back into the constituent linear layers.

Bit-exactness requirements that this file preserves:
  - SVD on float32 then cast back to param.dtype  (vllm_worker_extn:73-77)
  - P generation: torch.Generator().manual_seed(seed + v_idx),
                  P = torch.randn(u, rank, rank) cast to param.dtype
  - v generation: torch.Generator().manual_seed(seed),
                  epsilon = torch.randn(v_dim); v = sigma * epsilon
  - sorted(v_group_keys) order matches what vLLM uses to slice v_flat
  - iteration order (sets v_idx 0..N-1):
      layers_by_type.items() in INSERTION order, then layer_idx 0..31
"""
from __future__ import annotations
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# Source of truth.
TINYLORA_CONFIGS = {
    "ultra_tiny": {"u": 1, "ntie": 100, "rank": 2},
    "tiny":       {"u": 1, "ntie": 10,  "rank": 2},
    "small":      {"u": 2, "ntie": 5,   "rank": 2},
    "medium":     {"u": 4, "ntie": 2,   "rank": 2},
    "large":      {"u": 8, "ntie": 1,   "rank": 2},
}


# The pattern list used by vllm_worker_extn (order matters: first match wins).
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "up_proj", "down_proj", "gate_proj"]


@dataclass
class LayerFusedInfo:
    """Describes how a fused virtual matrix maps to HF module names.

    fused_dim: tuple of (rows_per_member,) for splitting the fused delta back
    member_modules: list of HF nn.Linear modules, in stacking order
    """
    member_modules: List[torch.nn.Linear]
    member_names:   List[str]
    fused_dim:      Tuple[int, ...]


@dataclass
class TLState:
    """Holds SVD + P data for one logical "module" (vLLM grouping)."""
    U:   torch.Tensor
    S:   torch.Tensor
    Vt:  torch.Tensor
    P:   torch.Tensor          # (u, rank, rank)
    v_group: str
    fused: LayerFusedInfo
    applied_delta: torch.Tensor | None = None  # cached for restoration


class HFTinyLoRA:
    """HF-side TinyLoRA wrapper.

    Usage:
      tl = HFTinyLoRA(hf_model, cfg_name="tiny", seed=42).build()
      tl.apply(seed=12345, sigma=0.05)        # mutates model weights in place
      ...forward(...)
      tl.restore()                            # undo
    """

    def __init__(self, hf_model, cfg_name: str = "tiny", seed: int = 42):
        cfg = TINYLORA_CONFIGS[cfg_name]
        self.model   = hf_model
        self.cfg_name = cfg_name
        self.rank    = cfg["rank"]
        self.u       = cfg["u"]
        self.ntie    = cfg["ntie"]
        self.seed    = seed
        self.tl_modules: Dict[str, TLState] = {}     # logical module-name -> TLState
        self.tl_v_groups: Dict[str, dict] = {}       # v_group -> {u, modules}
        self.tl_v_group_keys: List[str] = []         # sorted list (matches vLLM)
        self.tl_v_dim: int = 0
        self._built = False

    # ---- build ----
    def build(self, svd_cache: dict | None = None) -> "HFTinyLoRA":
        """Construct SVDs and P matrices.  Idempotent.

        svd_cache: optional pre-populated dict { logical_name : (U,S,Vt) }
                   reused across configs to avoid recomputing SVDs.
                   After build, any new SVDs are written back to svd_cache.
        """
        if self._built:
            return self
        if svd_cache is None:
            svd_cache = {}

        m = self.model
        # Enumerate per-layer fused groups in vLLM-equivalent order.
        # We walk model.layers in index order.
        layers = m.model.layers
        # Build a dict of logical_name -> LayerFusedInfo
        # In vLLM's named_parameters() the order per layer is:
        #   self_attn.qkv_proj.weight  (-> q_proj group)
        #   self_attn.o_proj.weight    (-> o_proj group)
        #   mlp.gate_up_proj.weight    (-> up_proj group)
        #   mlp.down_proj.weight       (-> down_proj group)
        # We preserve that order.
        layers_by_type: Dict[str, List[Tuple[str, LayerFusedInfo]]] = {}
        for layer_idx, layer in enumerate(layers):
            attn = layer.self_attn
            mlp  = layer.mlp

            # qkv fused (vLLM logical name = q_proj)
            q_name = f"L{layer_idx}.qkv"
            q_info = LayerFusedInfo(
                member_modules=[attn.q_proj, attn.k_proj, attn.v_proj],
                member_names=  [f"layers.{layer_idx}.self_attn.q_proj.weight",
                                f"layers.{layer_idx}.self_attn.k_proj.weight",
                                f"layers.{layer_idx}.self_attn.v_proj.weight"],
                fused_dim=(attn.q_proj.weight.shape[0],
                           attn.k_proj.weight.shape[0],
                           attn.v_proj.weight.shape[0]),
            )
            layers_by_type.setdefault("q_proj", []).append((q_name, q_info))

            # o_proj
            o_name = f"L{layer_idx}.o"
            o_info = LayerFusedInfo(
                member_modules=[attn.o_proj],
                member_names=  [f"layers.{layer_idx}.self_attn.o_proj.weight"],
                fused_dim=(attn.o_proj.weight.shape[0],),
            )
            layers_by_type.setdefault("o_proj", []).append((o_name, o_info))

            # gate_up fused (vLLM logical name = up_proj)
            up_name = f"L{layer_idx}.gate_up"
            up_info = LayerFusedInfo(
                member_modules=[mlp.gate_proj, mlp.up_proj],
                member_names=  [f"layers.{layer_idx}.mlp.gate_proj.weight",
                                f"layers.{layer_idx}.mlp.up_proj.weight"],
                fused_dim=(mlp.gate_proj.weight.shape[0],
                           mlp.up_proj.weight.shape[0]),
            )
            layers_by_type.setdefault("up_proj", []).append((up_name, up_info))

            # down_proj
            d_name = f"L{layer_idx}.down"
            d_info = LayerFusedInfo(
                member_modules=[mlp.down_proj],
                member_names=  [f"layers.{layer_idx}.mlp.down_proj.weight"],
                fused_dim=(mlp.down_proj.weight.shape[0],),
            )
            layers_by_type.setdefault("down_proj", []).append((d_name, d_info))

        # Now mirror the SVD/P loop from vllm_worker_extn (lines 60-82).
        v_idx = 0
        for mtype, layer_list in layers_by_type.items():
            for layer_idx, (lname, finfo) in enumerate(layer_list):
                group_idx = layer_idx // self.ntie
                v_key = f"{mtype}_g{group_idx}"

                if v_key not in self.tl_v_groups:
                    self.tl_v_groups[v_key] = {"u": self.u, "module_names": []}
                self.tl_v_groups[v_key]["module_names"].append(lname)

                # Build the fused weight (stack along dim 0) on CPU as float32,
                # matching vLLM "W = param.data.float()".
                first_mod = finfo.member_modules[0]
                device = first_mod.weight.device
                dtype  = first_mod.weight.dtype
                cache_key = f"{lname}|rank={self.rank}"
                if cache_key in svd_cache:
                    U, S, Vt = svd_cache[cache_key]
                else:
                    with torch.no_grad():
                        Ws = [mod.weight.data for mod in finfo.member_modules]
                        W_fused = torch.cat([w.float() for w in Ws], dim=0)
                        U_full, S_full, Vt_full = torch.linalg.svd(
                            W_fused, full_matrices=False)
                        U  = U_full[:, :self.rank].to(device, dtype)
                        S  = torch.diag(S_full[:self.rank]).to(device, dtype)
                        Vt = Vt_full[:self.rank, :].to(device, dtype)
                        del W_fused, U_full, S_full, Vt_full
                    svd_cache[cache_key] = (U, S, Vt)

                # P: torch.Generator().manual_seed(seed + v_idx)
                gen = torch.Generator().manual_seed(int(self.seed) + v_idx)
                P = torch.randn(self.u, self.rank, self.rank, generator=gen)
                P = P.to(device, dtype)
                v_idx += 1

                self.tl_modules[lname] = TLState(
                    U=U, S=S, Vt=Vt, P=P, v_group=v_key, fused=finfo,
                    applied_delta=None,
                )

        self.tl_v_group_keys = sorted(self.tl_v_groups.keys())
        self.tl_v_dim = len(self.tl_v_group_keys) * self.u
        self._built = True
        return self

    # ---- v slicing ----
    def _v_slice(self, v_flat: torch.Tensor, group_key: str) -> torch.Tensor:
        idx = self.tl_v_group_keys.index(group_key)
        return v_flat[idx * self.u : (idx + 1) * self.u]

    @staticmethod
    def generate_v_from_seed(seed: int, sigma: float, v_dim: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(int(seed))
        eps = torch.randn(v_dim, generator=gen)
        return float(sigma) * eps

    # ---- apply / restore ----
    @torch.no_grad()
    def apply(self, seed: int, sigma: float):
        """Apply perturbation in-place.  Stores delta for restoration."""
        v = self.generate_v_from_seed(seed, sigma, self.tl_v_dim)
        for lname, st in self.tl_modules.items():
            v_slice = self._v_slice(v, st.v_group).to(st.U.device, st.U.dtype)
            # delta = U S (sum_i v_i P_i) Vt   (vLLM line 118-119)
            R = torch.einsum("i,ijk->jk", v_slice, st.P)
            delta_fused = st.U @ st.S @ R @ st.Vt    # shape: (rows_fused, in_dim)
            # Split delta along dim 0 according to fused_dim and add into HF
            # member weights.
            offsets = [0]
            for d in st.fused.fused_dim:
                offsets.append(offsets[-1] + d)
            parts = []
            for k, mod in enumerate(st.fused.member_modules):
                a, b = offsets[k], offsets[k + 1]
                part = delta_fused[a:b]
                parts.append(part.clone())  # keep for restoration
                mod.weight.data.add_(part)
            st.applied_delta = parts        # cached for restore

    @torch.no_grad()
    def restore(self):
        for lname, st in self.tl_modules.items():
            if st.applied_delta is None:
                continue
            for mod, part in zip(st.fused.member_modules, st.applied_delta):
                mod.weight.data.sub_(part)
            st.applied_delta = None

    def info(self) -> dict:
        return {
            "cfg":     self.cfg_name,
            "v_dim":   self.tl_v_dim,
            "groups":  len(self.tl_v_group_keys),
            "modules": len(self.tl_modules),
            "u":       self.u,
            "ntie":    self.ntie,
            "rank":    self.rank,
            "v_group_keys_sorted": self.tl_v_group_keys,
        }
