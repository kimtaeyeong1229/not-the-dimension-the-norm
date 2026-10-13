
from dataclasses import dataclass
from typing import List

@dataclass
class SweepConfig:
    id: str
    sigma_values: List[float]
    k_values: List[int]
    population_size: int
    train_samples: int
    rank: int

_BASELINE_SIGMAS = [0.01, 0.05, 0.1, 0.5, 1.0]
_LOW_SIGMAS      = [0.001, 0.005, 0.01, 0.05, 0.1]
_HIGH_SIGMAS     = [0.1, 0.5, 1.0, 5.0, 10.0]

_BASELINE_K   = [1, 10, 40, 50, 100]
_K_PLUS_200   = [1, 10, 40, 50, 100, 200]

SWEEP_CONFIGS = {
    "O1_baseline":  SweepConfig("O1_baseline",  _BASELINE_SIGMAS, _BASELINE_K, 1000, 200, 2),

    "O2_K":         SweepConfig("O2_K",         _BASELINE_SIGMAS, _K_PLUS_200, 1000, 200, 2),

    "O3_N100":      SweepConfig("O3_N100",      _BASELINE_SIGMAS, _BASELINE_K,  100, 200, 2),
    "O4_N500":      SweepConfig("O4_N500",      _BASELINE_SIGMAS, _BASELINE_K,  500, 200, 2),
    "O5_N2000":     SweepConfig("O5_N2000",     _BASELINE_SIGMAS, _BASELINE_K, 2000, 200, 2),

    "O6_ts50":      SweepConfig("O6_ts50",      _BASELINE_SIGMAS, _BASELINE_K, 1000,  50, 2),
    "O7_ts100":     SweepConfig("O7_ts100",     _BASELINE_SIGMAS, _BASELINE_K, 1000, 100, 2),
    "O8_ts500":     SweepConfig("O8_ts500",     _BASELINE_SIGMAS, _BASELINE_K, 1000, 500, 2),

    "O9_r1":        SweepConfig("O9_r1",        _BASELINE_SIGMAS, _BASELINE_K, 1000, 200, 1),
    "O10_r4":       SweepConfig("O10_r4",       _BASELINE_SIGMAS, _BASELINE_K, 1000, 200, 4),
    "O11_r8":       SweepConfig("O11_r8",       _BASELINE_SIGMAS, _BASELINE_K, 1000, 200, 8),

    "O12_sigma_low":  SweepConfig("O12_sigma_low",  _LOW_SIGMAS,  _BASELINE_K, 1000, 200, 2),
    "O13_sigma_high": SweepConfig("O13_sigma_high", _HIGH_SIGMAS, _BASELINE_K, 1000, 200, 2),
}

SWEEP_ORDER = [
    "O1_baseline",
    "O2_K",
    "O3_N100", "O4_N500", "O5_N2000",
    "O6_ts50", "O7_ts100", "O8_ts500",
    "O9_r1", "O10_r4", "O11_r8",
    "O12_sigma_low", "O13_sigma_high",
]

DEFAULT_MODEL    = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DATASET  = "gsm8k"
TINYLORA_U       = 1
TINYLORA_NTIE    = 10
DEFAULT_SEEDS    = [42, 1, 2]
DEFAULT_MAX_TOKENS = 1024
