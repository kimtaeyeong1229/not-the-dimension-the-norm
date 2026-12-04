"""Experiment A analysis: recompute per-seed K-ensemble accuracy + paired comparison across arms on the same items (McNemar exact, paired bootstrap).

Reapplies the same majority vote and scoring as run_vllm.run_ensemble (handler.extract_answer_for_voting, scoring via is_voted_answer_correct or compute_reward) to the saved responses.
R2/R3 responses are saved only for seeds 1 and 2, so the paired comparison uses those two seeds (+ the 600 items of both seeds combined).

Usage (from the repository root):
  docker run --rm -v $PWD:/workspace subspace \
    python3 ablation/second_cell_frame/paired.py results/ablation/second_cell_frame results/ablation/second_cell_frame/paired_results.json
"""
import gzip
import json
import os
import sys
from collections import Counter
from math import comb

import numpy as np

sys.path[:0] = ["/workspace", "/workspace/src"]
from data_handlers import get_dataset_handler  # noqa: E402
from run_vllm import load_data  # noqa: E402

OUT, DST = sys.argv[1], sys.argv[2]
KS = (1, 10, 40, 50, 100)
handler = get_dataset_handler("math500")
_, test = load_data("math500", 200, None)
assert len(test) == 300


def resp_path(seed, arm):
    base = os.path.join(OUT, f"seed{seed}")
    if arm == "svd":
        return os.path.join(base, "svd_tiny/Qwen2.5-0.5B-Instruct_math500/responses/tl_randopt_tiny_responses.json")
    return os.path.join(base, {"r2": "r2_per_module", "r3": "r3_m_global"}[arm], "responses.json")


def vote_answer(resp):
    r = handler.extract_answer_for_voting(resp)
    return (r[0] if r[1] else "") if isinstance(r, tuple) else r


def correctness(seed, arm):
    p = resp_path(seed, arm)
    # stored compressed as .json.gz in the repository (avoids GitHub 50MB warning)
    resp = json.load(gzip.open(p + ".gz", "rt")) if not os.path.exists(p) else json.load(open(p))
    answers = [[vote_answer(x) for x in resp[str(m)]] for m in range(len(resp))]
    out = {}
    for k in KS:
        c = []
        for j, item in enumerate(test):
            votes = [answers[m][j] for m in range(k) if answers[m][j]]
            maj = Counter(votes).most_common(1)[0][0] if votes else ""
            gt = item.get("ground_truth")
            if hasattr(handler, "is_voted_answer_correct"):
                r = handler.is_voted_answer_correct(maj, gt)
            else:
                r = handler.compute_reward(handler.format_answer_for_check(maj), gt)
            c.append(int(float(r) > 0))
        out[k] = np.array(c)
    return out


def mcnemar(a, b):
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def boot_ci(a, b, reps=10000, rng=np.random.default_rng(0)):
    d = (b - a).astype(float)
    idx = rng.integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


res = {"acc": {}, "paired": {}}
corr = {}
for seed in (42, 1, 2):
    for arm in ("svd", "r2", "r3"):
        if os.path.exists(resp_path(seed, arm)) or os.path.exists(resp_path(seed, arm) + ".gz"):
            corr[(seed, arm)] = correctness(seed, arm)
            res["acc"][f"{seed}/{arm}"] = {k: float(v.mean()) for k, v in corr[(seed, arm)].items()}
            print(seed, arm, " ".join(f"K{k}={v.mean():.3f}" for k, v in corr[(seed, arm)].items()), flush=True)

for arm in ("r2", "r3"):
    for k in KS:
        for label, seeds in (("1", (1,)), ("2", (2,)), ("1+2", (1, 2))):
            a = np.concatenate([corr[(s, "svd")][k] for s in seeds])
            b = np.concatenate([corr[(s, arm)][k] for s in seeds])
            n01, n10, p = mcnemar(a, b)
            d, lo, hi = boot_ci(a, b)
            res["paired"][f"{arm}-svd/K{k}/seed{label}"] = dict(diff=d, ci=[lo, hi], arm_only=n01, svd_only=n10, mcnemar_p=p)
            if k == 40 or label == "1+2":
                print(f"{arm}-svd K={k:3d} seed {label:3s}: {d*100:+5.1f} pts [{lo*100:+5.1f}, {hi*100:+5.1f}]  "
                      f"{arm}-only {n01:3d} / svd-only {n10:3d}  McNemar p={p:.3f}")

json.dump(res, open(DST, "w"), indent=1)
