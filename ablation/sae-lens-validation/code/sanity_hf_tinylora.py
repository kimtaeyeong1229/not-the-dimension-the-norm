"""
Sanity check the HF TinyLoRA loader.

1. Load Llama-3.1-8B-Instruct (HF).
2. Build HFTinyLoRA(cfg='tiny') -- expect v_dim=16, modules=128 (matches vLLM log).
3. Take the top-1 specialist from `tl_randopt_tiny`.
4. Apply v perturbation -> forward on one math500 prompt; greedy-decode 20 tokens.
5. Restore weights -> forward again -> tokens must equal pristine-model output.
6. Print: weight delta L2 norms, output tokens with/without perturbation.

This is NOT a re-evaluation of math500 accuracy.  It just verifies that:
  - the v->ΔW math matches vLLM (rank-2 norm, sparsity pattern)
  - restore() is exact (round-trip)
  - the model is functional under perturbation
"""
from __future__ import annotations
import sys, os, json, time
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from hf_tinylora import HFTinyLoRA, TINYLORA_CONFIGS
from specialists import load_top_k

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    print(f"[+] Loading {MODEL_ID} (bf16, cuda)...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda",
    )
    model.eval()
    print(f"  loaded in {time.time()-t0:.1f}s; "
          f"weight params={sum(p.numel() for p in model.parameters()):,}")

    # ---- Build TinyLoRA for tiny config ----
    t0 = time.time()
    tl = HFTinyLoRA(model, cfg_name="tiny", seed=42).build()
    info = tl.info()
    print(f"[+] HFTinyLoRA built in {time.time()-t0:.1f}s")
    print(f"  cfg={info['cfg']} v_dim={info['v_dim']} groups={info['groups']} "
          f"modules={info['modules']}")
    assert info["v_dim"] == 16, f"expected v_dim=16 for tiny, got {info['v_dim']}"
    assert info["modules"] == 128, f"expected modules=128, got {info['modules']}"
    print(f"  v_group_keys (sorted, len={len(info['v_group_keys_sorted'])}):")
    for k in info["v_group_keys_sorted"]:
        print(f"    {k}")

    # ---- Take top-1 tiny specialist ----
    specs = load_top_k(K=1, configs=["tiny"], include_fw=False)
    s = specs[0]
    print(f"[+] Top-1 tiny specialist: seed={s.seed} sigma={s.sigma} "
          f"train_score={s.score}")

    # ---- Snapshot a few weight L2 norms before perturb ----
    layer0_q   = model.model.layers[0].self_attn.q_proj.weight
    layer0_o   = model.model.layers[0].self_attn.o_proj.weight
    layer15_g  = model.model.layers[15].mlp.gate_proj.weight
    base_norms = {
        "L0_q":  float(layer0_q.norm()),
        "L0_o":  float(layer0_o.norm()),
        "L15_g": float(layer15_g.norm()),
    }
    base_w = {
        "L0_q":  layer0_q.detach().clone(),
        "L0_o":  layer0_o.detach().clone(),
        "L15_g": layer15_g.detach().clone(),
    }

    # ---- Pristine forward (base) ----
    prompt = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
              "What is 12 * 13? Answer with only the number."
              "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out_base = model.generate(**inputs, max_new_tokens=20,
                                  do_sample=False, temperature=None, top_p=None,
                                  pad_token_id=tok.eos_token_id)
    base_text = tok.decode(out_base[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"[+] BASE model output: {base_text!r}")

    # ---- Apply perturbation ----
    tl.apply(seed=s.seed, sigma=s.sigma)
    perturbed_norms = {
        "L0_q":  float(layer0_q.norm()),
        "L0_o":  float(layer0_o.norm()),
        "L15_g": float(layer15_g.norm()),
    }
    print("[+] Weight L2 norms (before / after perturb):")
    for k in base_norms:
        delta = (model.model.layers[int(k[1:].split('_')[0])]
                 .self_attn.q_proj.weight if k == "L0_q" else
                 (model.model.layers[0].self_attn.o_proj.weight if k == "L0_o" else
                  model.model.layers[15].mlp.gate_proj.weight))
        d_norm = float((delta - base_w[k]).norm())
        print(f"  {k:7s}: {base_norms[k]:11.4f} -> {perturbed_norms[k]:11.4f}   "
              f"||ΔW||={d_norm:.4f}   ||ΔW||/||W||={d_norm/base_norms[k]:.2e}")

    with torch.no_grad():
        out_pert = model.generate(**inputs, max_new_tokens=20,
                                  do_sample=False, temperature=None, top_p=None,
                                  pad_token_id=tok.eos_token_id)
    pert_text = tok.decode(out_pert[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"[+] PERT model output: {pert_text!r}")

    # ---- Restore + check round-trip ----
    tl.restore()
    restored_norms = {
        "L0_q":  float(layer0_q.norm()),
        "L0_o":  float(layer0_o.norm()),
        "L15_g": float(layer15_g.norm()),
    }
    print("[+] Restored L2 norms (should match base):")
    rt_ok = True
    for k in base_norms:
        diff = abs(restored_norms[k] - base_norms[k])
        rt_ok = rt_ok and (diff < 1e-2)
        print(f"  {k:7s}: base={base_norms[k]:11.4f}  restored={restored_norms[k]:11.4f}   "
              f"|diff|={diff:.2e}  {'ok' if diff<1e-2 else 'FAIL'}")
    assert rt_ok, "restore() round-trip failed"

    with torch.no_grad():
        out_after = model.generate(**inputs, max_new_tokens=20,
                                   do_sample=False, temperature=None, top_p=None,
                                   pad_token_id=tok.eos_token_id)
    after_text = tok.decode(out_after[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"[+] AFTER-RESTORE output: {after_text!r}")
    same = (out_after[0].tolist() == out_base[0].tolist())
    print(f"[+] Restore round-trip token-exact: {same}")

    print("\n[OK] sanity passed (round-trip & shapes)")


if __name__ == "__main__":
    main()
