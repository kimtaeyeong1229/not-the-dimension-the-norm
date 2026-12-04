# Update norms

Measures the actual weight update ||dW|| that each frame applies, rebuilding the
frames with the same seeds and construction as the experiment code (no GPU needed).

- `delta_norms.py`: per-module ratio between the scale-matched random lift and the SVD lift
  on the control model (Qwen2.5-0.5B-Instruct, 96 fused modules). Output `delta_norms.json`.
- `delta_norms_settings.py`: relative update ||dW|| / ||W|| of the SVD frame for every
  capacity config and sigma in the search grid. Output `delta_norms_settings.json`.

## Main numbers

| Quantity | Median | 5 to 95% |
|---|---|---|
| R2 per-module alpha lift / SVD lift | 0.84x | 0.51 to 2.0x |
| R3 global alpha lift / SVD lift | 0.87x | 0.42 to 2.2x |
| Raw random lift (no alpha) / SVD lift | 9,400x | 4,300 to 48,000x |
| SVD frame ||dW|| / ||W||, sigma = 0.05 | 0.87% | 0.34 to 1.7% |

## Reproduce

```bash
python3 -I analysis/update_norms/delta_norms.py <model.safetensors> delta_norms.json
python3 -I analysis/update_norms/delta_norms_settings.py <model.safetensors> delta_norms_settings.json
```

`<model.safetensors>` is the Qwen2.5-0.5B-Instruct checkpoint. Run inside the
`subspace` image or `vllm/vllm-openai:v0.8.5`.
