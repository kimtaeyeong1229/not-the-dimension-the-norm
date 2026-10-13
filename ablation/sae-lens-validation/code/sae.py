"""
Llama-Scope SAE loader and encoder.

Wraps the OpenMOSS Llama-Scope SAE checkpoints (fnlp/Llama3_1-8B-Base-LXR-8x).
We only need the encoder pre-activation (z) and the post-JumpReLU activation
(z_relu).

Hyperparams come straight from the published hyperparams.json:
  d_model=4096, d_sae=32768, expansion_factor=8
  act_fn='jumprelu', jump_relu_threshold=0.35546875
  norm_activation='dataset-wise' with dataset_average_activation_norm.in=10.8125
    -> normalize input by dividing by 10.8125
  apply_decoder_bias_to_pre_encoder=False  (do NOT subtract dec.bias before enc)
"""
from __future__ import annotations
import json
import os
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO_ID    = "fnlp/Llama3_1-8B-Base-LXR-8x"
CACHE_HOME = os.environ.get("HF_HOME", "/workspace/.cache/huggingface")


def _layer_dir(layer: int) -> str:
    return f"Llama3_1-8B-Base-L{layer}R-8x"


class LlamaScopeSAE(nn.Module):
    """JumpReLU SAE (encode-only path used here).

    forward(x: [..., d_model] in bf16/fp32) -> dict
       z      : pre-activation               (..., d_sae)
       z_relu : post JumpReLU                 (..., d_sae)
       mask   : boolean active mask          (..., d_sae)
    """
    def __init__(self, layer: int):
        super().__init__()
        self.layer = layer
        hparam_path = hf_hub_download(REPO_ID, f"{_layer_dir(layer)}/hyperparams.json")
        with open(hparam_path) as f:
            h = json.load(f)
        self.d_model = int(h["d_model"])
        self.d_sae   = int(h["d_sae"])
        self.thr     = float(h["jump_relu_threshold"])
        self.norm_in = float(h["dataset_average_activation_norm"]["in"])
        self.apply_dec_bias_pre_enc = bool(h["apply_decoder_bias_to_pre_encoder"])
        self.use_decoder_bias       = bool(h["use_decoder_bias"])

        # Encoder weight (d_sae, d_model), decoder weight (d_model, d_sae).
        # Stored as bf16; we keep bf16 for memory and let math run in bf16.
        ckpt_path = hf_hub_download(REPO_ID, f"{_layer_dir(layer)}/checkpoints/final.safetensors")
        tensors = {}
        with safe_open(ckpt_path, framework="pt") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        self.register_buffer("W_enc", tensors["encoder.weight"])      # (d_sae, d_model)
        self.register_buffer("b_enc", tensors["encoder.bias"])        # (d_sae,)
        self.register_buffer("W_dec", tensors["decoder.weight"])      # (d_model, d_sae)
        self.register_buffer("b_dec", tensors["decoder.bias"])        # (d_model,)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> dict:
        """x: (..., d_model). Returns sparse feature activations."""
        x = x.to(self.W_enc.dtype)
        # 1. Normalize input by dataset-wise norm.
        x_norm = x / self.norm_in
        # 2. (optional) subtract decoder bias before encode -- disabled here.
        if self.apply_dec_bias_pre_enc:
            x_norm = x_norm - self.b_dec
        # 3. Linear.
        z = x_norm @ self.W_enc.T + self.b_enc       # (..., d_sae)
        # 4. JumpReLU: pass-through if z > thr else 0.
        mask = z > self.thr
        z_relu = torch.where(mask, z, torch.zeros_like(z))
        return {"z": z, "z_relu": z_relu, "mask": mask}


if __name__ == "__main__":
    import time
    t0 = time.time()
    sae = LlamaScopeSAE(layer=15)
    print(f"Loaded L15R-8x in {time.time()-t0:.1f}s")
    print(f"  d_model={sae.d_model}, d_sae={sae.d_sae}, thr={sae.thr}, norm_in={sae.norm_in}")
    x = torch.randn(2, 5, 4096) * 10
    out = sae.encode(x)
    print(f"  encode test: z.shape={out['z'].shape}, "
          f"active per token mean={out['mask'].sum(-1).float().mean().item():.1f}")
