
MODELS = {
    "qwen2.5-0.5b": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_b": 0.5,
        "family": "qwen2.5",
        "source": "both",
    },

    "qwen2.5-1.5b": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "params_b": 1.5,
        "family": "qwen2.5",
        "source": "both",
    },

    "qwen2.5-3b": {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "params_b": 3.0,
        "family": "qwen2.5",
        "source": "both",
    },
    "llama3.2-3b": {
        "name": "meta-llama/Llama-3.2-3B-Instruct",
        "params_b": 3.0,
        "family": "llama",
        "source": "tinylora",
    },

    "qwen2.5-7b": {
        "name": "Qwen/Qwen2.5-7B-Instruct",
        "params_b": 7.0,
        "family": "qwen2.5",
        "source": "tinylora",
    },
    "olmo3-7b": {
        "name": "allenai/OLMo-2-1124-7B-Instruct",
        "params_b": 7.0,
        "family": "olmo",
        "source": "thickets",
    },
    "llama3.1-8b": {
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "params_b": 8.0,
        "family": "llama",
        "source": "both",
    },

}

TINYLORA_CONFIGS = {
    "ultra_tiny": {"u": 1, "ntie": 100, "rank": 2},
    "tiny": {"u": 1, "ntie": 10, "rank": 2},
    "small": {"u": 2, "ntie": 5, "rank": 2},
    "medium": {"u": 4, "ntie": 2, "rank": 2},
    "large": {"u": 8, "ntie": 1, "rank": 2},
}

RANDOPT_CONFIGS = {
    "small_model": {
        "population_size": 1000,
        "tl_sigma_values": [0.01, 0.05, 0.1, 0.5, 1.0],
        "fw_sigma_values": [0.001, 0.002, 0.005, 0.01],
        "top_k_ratios": [0.01, 0.02, 0.05, 0.1],
    },
    "large_model": {
        "population_size": 500,
        "tl_sigma_values": [0.01, 0.05, 0.1, 0.5, 1.0],
        "fw_sigma_values": [0.0005, 0.001, 0.002, 0.005],
        "top_k_ratios": [0.01, 0.02, 0.05, 0.1],
    },
    "cpu_test": {
        "population_size": 10,
        "tl_sigma_values": [0.1, 0.5, 1.0],
        "fw_sigma_values": [0.005, 0.01],
        "top_k_ratios": [0.1, 0.2],
    },
}

BENCHMARKS = {
    "gsm8k": {
        "name": "GSM8K",
        "type": "math",
        "train_samples": 200,
        "test_samples": 1319,
    },
    "math500": {
        "name": "MATH-500",
        "type": "math",
        "train_samples": 200,
        "test_samples": 500,
    },
    "countdown": {
        "name": "Countdown",
        "type": "arithmetic",
        "train_samples": 200,
        "test_samples": 300,
    },
}

def get_model_config(model_key: str) -> dict:
    if model_key in MODELS:
        return MODELS[model_key]
    for key, cfg in MODELS.items():
        if model_key in key or model_key in cfg["name"]:
            return cfg
    raise ValueError(f"Unknown model: {model_key}. Available: {list(MODELS.keys())}")

def get_randopt_config(params_b: float, cpu_test: bool = False) -> dict:
    if cpu_test:
        return RANDOPT_CONFIGS["cpu_test"]
    return RANDOPT_CONFIGS["small_model" if params_b <= 3.0 else "large_model"]

def list_models(max_size_b: float = None) -> list:
    models = []
    for key, cfg in MODELS.items():
        if max_size_b is None or cfg["params_b"] <= max_size_b:
            models.append((key, cfg))
    return sorted(models, key=lambda x: x[1]["params_b"])

def print_experiment_matrix():
    print(f"{'Model':<25} {'Size':<8} {'Family':<10} {'Source':<10}")
    print("-" * 55)
    for key, cfg in sorted(MODELS.items(), key=lambda x: x[1]["params_b"]):
        print(f"{key:<25} {cfg['params_b']:<8.1f} {cfg['family']:<10} {cfg['source']:<10}")

    print(f"\nTinyLoRA configs: {list(TINYLORA_CONFIGS.keys())}")
    print(f"Benchmarks: {list(BENCHMARKS.keys())}")

if __name__ == "__main__":
    print_experiment_matrix()
