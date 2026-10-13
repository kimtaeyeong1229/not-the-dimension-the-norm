from __future__ import annotations

ATTN_MODULES = ["v_proj", "o_proj"]
MLP_MODULES = ["up_proj", "down_proj"]
BOTH_MODULES = ATTN_MODULES + MLP_MODULES

LAYER_GROUPS_QWEN_0_5B = {
    "all":   None,
    "early": (0, 7),
    "mid":   (8, 15),
    "late":  (16, 23),
}

def _cell(layer_group, module_kind, expected_v_dim):
    if module_kind == "attn-only":
        target_modules = ATTN_MODULES
    elif module_kind == "MLP-only":
        target_modules = MLP_MODULES
    elif module_kind == "both":
        target_modules = BOTH_MODULES
    else:
        raise ValueError(f"unknown module_kind: {module_kind}")
    return {
        "layer_group": layer_group,
        "module_kind": module_kind,
        "layer_range": LAYER_GROUPS_QWEN_0_5B[layer_group],
        "target_modules": list(target_modules),
        "expected_v_dim": expected_v_dim,
    }

CELLS = {
    "O1":  _cell("all",   "both",      12),
    "O2":  _cell("all",   "attn-only",  6),
    "O3":  _cell("all",   "MLP-only",   6),
    "O4":  _cell("early", "both",       4),
    "O5":  _cell("early", "attn-only",  2),
    "O6":  _cell("early", "MLP-only",   2),
    "O7":  _cell("mid",   "both",       4),
    "O8":  _cell("mid",   "attn-only",  2),
    "O9":  _cell("mid",   "MLP-only",   2),
    "O10": _cell("late",  "both",       4),
    "O11": _cell("late",  "attn-only",  2),
    "O12": _cell("late",  "MLP-only",   2),
}

SEEDS = [42, 1, 2]

DEFAULTS = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "dataset": "gsm8k",
    "train_samples": 200,
    "test_samples": None,
    "rank": 2,
    "u": 1,
    "ntie": 10,
    "population_size": 1000,
    "tl_sigma_values": [0.01, 0.05, 0.1, 0.5, 1.0],
    "top_k_ratios": [0.01, 0.04, 0.05, 0.1],
    "max_tokens": 1024,
    "num_engines": 1,
    "gpu_memory": 0.85,
    "precision": "bfloat16",
}
