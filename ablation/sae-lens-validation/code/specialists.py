"""
Pull top-K specialist perturbations from
  results/Llama-3.1-8B-Instruct_math500/checkpoints/<cfg>/sampling_*_checkpoint.json
into a single canonical list (config_name, seed, sigma, train_score, rank).
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass
from typing import List, Optional

RESULTS_DIR = "/root/tinylora_with_neuralThicket/results/Llama-3.1-8B-Instruct_math500"
CKPT_DIR    = os.path.join(RESULTS_DIR, "checkpoints")

TL_CONFIGS = ["ultra_tiny", "tiny", "small", "medium", "large"]


@dataclass
class Specialist:
    """One perturbation -- either TL (cfg in TL_CONFIGS) or FW (cfg='fw')."""
    config: str       # "ultra_tiny","tiny","small","medium","large","fw"
    seed:   int
    sigma:  float
    score:  float     # train-set accuracy
    rank:   int       # 1 = best within its config


def _load_ckpt(path: str) -> List[dict]:
    with open(path) as f:
        d = json.load(f)
    return d["scores"]


def load_top_k(K: int = 30,
               configs: Optional[List[str]] = None,
               include_fw: bool = True) -> List[Specialist]:
    """Return top-K (by train score) specialists from each config."""
    if configs is None:
        configs = TL_CONFIGS[:]
    if include_fw and "fw" not in configs:
        configs = configs + ["fw"]

    out: List[Specialist] = []
    for cfg in configs:
        if cfg == "fw":
            p = os.path.join(CKPT_DIR, "fw_randopt", "sampling_fw_checkpoint.json")
        else:
            p = os.path.join(CKPT_DIR, f"tl_randopt_{cfg}", "sampling_tl_checkpoint.json")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        scores = _load_ckpt(p)
        scores_sorted = sorted(scores, key=lambda s: -s["score"])
        for i, s in enumerate(scores_sorted[:K]):
            out.append(Specialist(
                config=cfg, seed=int(s["seed"]), sigma=float(s["sigma"]),
                score=float(s["score"]), rank=i + 1))
    return out


if __name__ == "__main__":
    K = 30
    specs = load_top_k(K=K)
    from collections import Counter
    print(f"Loaded {len(specs)} specialists (K={K} per config)")
    print("Per-config:", Counter(s.config for s in specs))
    print("\nTop-5 of each config:")
    last_cfg = None
    for s in specs:
        if s.config != last_cfg:
            print(f"\n[{s.config}]")
            last_cfg = s.config
        if s.rank <= 5:
            print(f"  rank={s.rank} seed={s.seed} sigma={s.sigma} score={s.score:.3f}")
