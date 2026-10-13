"""
Build THE figure: behavioural t-SNE (LEFT) | thick black divider |
SAE feature heatmap (RIGHT).

Inputs:
  data/behavioral.npz      -- (61, n_problems) per-problem correctness  (vLLM)
  data/sae_signatures.npz  -- (181, 32768) SAE feature signatures        (HF)
  cache/neuronpedia_labels.json -- cached Neuronpedia auto-interp labels
"""
from __future__ import annotations
import json
import os
import time
import re
import urllib.error
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# sequential blue → red colormap for the SAE heatmap (tab:blue → tab:red)
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#1f77b4", "#d62728"])
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)

import sy_style as ss

ONLY_CFGS = ["base", "medium", "fw"]
NEUR_URL = ("https://www.neuronpedia.org/api/feature/"
            "llama3.1-8b/{layer}-llamascope-res-32k/{idx}")


def fetch_label(layer: int, idx: int, timeout: float = 12.0) -> str:
    req = urllib.request.Request(NEUR_URL.format(layer=layer, idx=idx),
                                 headers={"User-Agent": "sae-fetch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        exps = d.get("explanations") or []
        if exps:
            return (exps[0].get("description") or "").strip().split("\n")[0]
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        pass
    return ""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)

    # ---- behavioral data ----
    B = np.load(os.path.join(root, "data", "behavioral.npz"), allow_pickle=True)
    beh = B["correctness"].astype(np.float32)     # (61, n_problems)
    blabs = np.array([str(x) for x in B["labels"]])
    n_problems = beh.shape[1]
    print(f"[+] behavioural matrix: {beh.shape},  "
          f"groups: medium={(blabs=='medium').sum()}  fw={(blabs=='fw').sum()}  "
          f"base={(blabs=='base').sum()}")

    # mean accuracy by group
    for g in ["base", "medium", "fw"]:
        m = blabs == g
        if m.any():
            print(f"  {g:7s}: per-problem mean acc = {beh[m].mean(0).mean():.3f}")

    # behavioural t-SNE (subtract base baseline so "vs base" perturbation
    # behaviour shows up; otherwise base sits in the centre and dominates)
    base_idx = int(np.where(blabs == "base")[0][0])
    beh_delta = beh - beh[base_idx:base_idx + 1]
    norms = np.linalg.norm(beh_delta, axis=1, keepdims=True); norms[base_idx] = 1.0
    beh_n = beh_delta / (norms + 1e-9)
    emb_beh = TSNE(n_components=2, perplexity=12, init="pca",
                   random_state=0, learning_rate="auto").fit_transform(beh_n)
    truth = np.where(blabs == "fw", 1, np.where(blabs == "base", 2, 0))
    keep_metric = blabs != "base"
    km_beh = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(emb_beh)
    ari_beh = adjusted_rand_score(truth[keep_metric], km_beh.labels_[keep_metric])
    nmi_beh = normalized_mutual_info_score(truth[keep_metric], km_beh.labels_[keep_metric])
    try:
        sil_beh = silhouette_score(emb_beh[keep_metric], truth[keep_metric])
    except Exception:
        sil_beh = float("nan")
    print(f"  behavioural t-SNE  ARI={ari_beh:.3f}  NMI={nmi_beh:.3f}  sil={sil_beh:.3f}")

    # ---- SAE heatmap data (already computed earlier) ----
    S = np.load(os.path.join(root, "data", "sae_signatures.npz"), allow_pickle=True)
    A = np.load(os.path.join(root, "data", "activations.npz"), allow_pickle=True)
    sae_labs_full = np.array([str(x) for x in A["labels"]])
    keep = (sae_labs_full == "medium") | (sae_labs_full == "fw") | (sae_labs_full == "base")
    sae_idxs = np.where(keep)[0]
    sae_labs = sae_labs_full[sae_idxs]
    # Best layer from medium_only_metrics (L21)
    with open(os.path.join(root, "data", "medium_only_metrics.json")) as f:
        meta = json.load(f)
    L_best = int(meta["best_layer"])
    sae_h = S[f"h_L{L_best}"][sae_idxs].astype(np.float32)

    h_med = sae_h[sae_labs == "medium"].mean(0)
    h_fw  = sae_h[sae_labs == "fw"].mean(0)
    disc = h_med - h_fw
    K_PER_SIDE = 5
    # "shared MATH" features: pick from the largest min(h_med, h_fw)
    # candidates and KEEP only those whose Neuronpedia auto-interp
    # label contains a math-related keyword.  Otherwise the picks are
    # dominated by SAE bias-like features (function words, generic
    # context) that fire on every prompt regardless of math content.
    # Strict, word-boundary regex for unambiguously mathematical
    # vocabulary only.  Avoid generic words like "product"
    # (matches "production"), "sum" (rare in labels), "rate" etc.
    MATH_PAT = re.compile(
        r"\b("
        r"math|mathematic\w*|arithmetic\w*|algebra\w*|"
        r"geometr\w*|trigonom\w*|calculus|"
        r"equation\w*|theorem\w*|polynomial\w*|"
        r"numeric\w*|numeral\w*|digit\w*|integer\w*|"
        r"fraction\w*|percent\w*|percentag\w*|decimal\w*|"
        r"exponent\w*|logarithm\w*|derivative\w*|"
        r"probabilit\w*|statistic\w*"
        r")\b", re.I)
    def is_math_label(s: str) -> bool:
        return bool(MATH_PAT.search(s or ""))

    shared_strength = np.minimum(h_med, h_fw)
    N_CANDIDATES = 800
    cand_shared = np.argsort(-shared_strength)[:N_CANDIDATES]
    top_med = np.argsort(-disc)[:K_PER_SIDE]
    top_fw  = np.argsort(disc)[:K_PER_SIDE]
    # feat_idx for shared is filled after we have labels (need cache);
    # placeholder for now.
    feat_idx = list(top_med) + list(top_fw)
    feat_groups = ["medium"] * K_PER_SIDE + ["fw"] * K_PER_SIDE
    # candidate fetch happens below in the Neuronpedia loop

    # Neuronpedia labels (cached)
    cache_p = os.path.join(root, "cache", "neuronpedia_labels.json")
    cache = {}
    if os.path.isfile(cache_p):
        with open(cache_p) as f:
            cache = json.load(f)
    layer_key = str(L_best); cache.setdefault(layer_key, {})

    # Fetch labels for shared candidates first, then keep math-flavoured ones
    print(f"[+] scanning {len(cand_shared)} shared-strength candidates for math-related labels...")
    shared_math = []
    for fi in cand_shared:
        key = str(int(fi))
        if key not in cache[layer_key]:
            cache[layer_key][key] = fetch_label(L_best, int(fi))
            time.sleep(0.25)
        if is_math_label(cache[layer_key][key]):
            shared_math.append(int(fi))
            print(f"  ✓ #{int(fi):5d}  {cache[layer_key][key][:80]!r}")
            if len(shared_math) >= K_PER_SIDE:
                break
    if len(shared_math) < K_PER_SIDE:
        print(f"  ! only {len(shared_math)} math-labelled shared features found; "
              f"falling back to top shared-strength for the rest")
        for fi in cand_shared:
            if int(fi) not in shared_math:
                shared_math.append(int(fi))
                if len(shared_math) >= K_PER_SIDE:
                    break
    # Prepend shared block to feat_idx + feat_groups (which currently has med+fw)
    feat_idx = shared_math + feat_idx
    feat_groups = ["shared"] * K_PER_SIDE + feat_groups

    # Fetch labels for med+fw rows too (cached)
    for fi in feat_idx[K_PER_SIDE:]:
        key = str(int(fi))
        if key not in cache[layer_key]:
            cache[layer_key][key] = fetch_label(L_best, int(fi)); time.sleep(0.25)
    with open(cache_p, "w") as f:
        json.dump(cache, f, indent=2)

    def trunc(s, n=44):
        return (s[:n - 1] + "…") if len(s) > n else s
    ylabels = [f"#{int(fi):5d} · {trunc(cache[layer_key][str(int(fi))] or '[no label]', 36)}"
               for fi in feat_idx]

    order = np.concatenate([
        np.where(sae_labs == "medium")[0],
        np.where(sae_labs == "fw")[0],
        np.where(sae_labs == "base")[0],
    ])
    H = sae_h[order][:, feat_idx]
    Ht = H.T

    # ---- compose figures (two separate 1x1 panels) ----
    figd = os.path.join(root, "figures"); os.makedirs(figd, exist_ok=True)

    # ---- Figure 1: behavioural t-SNE (single 1x1 panel) ----
    fig1, axL = plt.subplots(figsize=(7.5, 7.0))
    ss.scatter_methods(axL, emb_beh, blabs, only=ONLY_CFGS,
                       size_o=85, size_base=260)
    axL.set_xlabel("t-SNE 1", fontproperties=ss.kf(10, bold=True))
    axL.set_ylabel("t-SNE 2", fontproperties=ss.kf(10, bold=True))
    axL.tick_params(labelbottom=False, labelleft=False)
    ss.legend(axL, loc="best", size=10)
    ss.save(fig1, os.path.join(figd, "behavioral_tsne.png"), cap_kr=None)
    print(f"  saved figures/behavioral_tsne.{{png,pdf}}")

    # ---- Figure 2: SAE feature heatmap (single 1x1 panel) ----
    fig2, axH = plt.subplots(figsize=(12.0, 9.0))
    # Pick vmax from the discriminating rows so per-specialist contrast
    # in medium/FW-specific rows stays visible; the shared/math rows
    # saturate to the cmap top.
    diff_block = Ht[K_PER_SIDE:]
    vmax = float(np.quantile(diff_block, 0.985))
    im = axH.imshow(Ht, aspect="auto", cmap="coolwarm", vmin=0, vmax=vmax,
                    interpolation="nearest")
    # Feature labels on the right side of the matrix.
    axH.yaxis.tick_right()
    axH.yaxis.set_label_position("right")
    axH.set_yticks(range(len(feat_idx)))
    axH.set_yticklabels(ylabels, fontproperties=ss.kf(9, bold=True))
    n_med = int((sae_labs == "medium").sum())
    n_fw  = int((sae_labs == "fw").sum())
    axH.set_xticks([n_med / 2 - 0.5,
                    n_med + n_fw / 2 - 0.5,
                    n_med + n_fw])
    axH.set_xticklabels([f"ours (v=256)", f"FW", "base"],
                        fontproperties=ss.kf(11, bold=True))
    axH.axvline(n_med - 0.5,        color="white", linewidth=2.0)
    axH.axvline(n_med + n_fw - 0.5, color="white", linewidth=2.0)
    axH.axhline(K_PER_SIDE - 0.5,     color="white", linewidth=2.0)
    axH.axhline(2 * K_PER_SIDE - 0.5, color="white", linewidth=2.0)
    # group labels on the LEFT margin
    n_rows = 3 * K_PER_SIDE
    grp_y = [1 - (K_PER_SIDE / 2) / n_rows,
             1 - (1.5 * K_PER_SIDE) / n_rows,
             1 - (2.5 * K_PER_SIDE) / n_rows]
    for y, txt, col in zip(grp_y,
                           ["shared\n(math)", "ours\n-specific", "FW\n-specific"],
                           ["#444444", "#1f77b4", "#ff7f0e"]):
        axH.text(-0.012, y, txt, transform=axH.transAxes,
                 va="center", ha="right",
                 fontproperties=ss.kf(10, bold=True), color=col)
    cbar = fig2.colorbar(im, ax=axH, pad=0.30, fraction=0.025)
    cbar.set_label("SAE feature mean activation", fontproperties=ss.kf(9, bold=True))
    ss.save(fig2, os.path.join(figd, "sae_heatmap.png"), cap_kr=None)
    print(f"  saved figures/sae_heatmap.{{png,pdf}}")

    # Remove the old combined figure if it exists, to avoid stale files
    for stale in ["sae_vs_tsne.png", "sae_vs_tsne.pdf"]:
        p = os.path.join(figd, stale)
        if os.path.isfile(p):
            os.remove(p)

    # ---- Figure 3: combined 1x2 (both panels side-by-side, no overlap) ----
    fig3 = plt.figure(figsize=(20.0, 9.0))
    # 3 columns: t-SNE | thin black divider | heatmap.  Generous wspace
    # so the heatmap's right-side y-axis labels + colorbar fit inside
    # the heatmap column and never spill into the t-SNE.
    gs3 = GridSpec(1, 3, figure=fig3, width_ratios=[1.0, 0.003, 1.65],
                   wspace=0.04, left=0.04, right=0.97, top=0.97, bottom=0.05)

    axL3 = fig3.add_subplot(gs3[0, 0])
    ss.scatter_methods(axL3, emb_beh, blabs, only=ONLY_CFGS,
                       size_o=85, size_base=260)
    axL3.set_xlabel("t-SNE 1", fontproperties=ss.kf(10, bold=True))
    axL3.set_ylabel("t-SNE 2", fontproperties=ss.kf(10, bold=True))
    axL3.tick_params(labelbottom=False, labelleft=False)
    ss.legend(axL3, loc="best", size=10)

    axM3 = fig3.add_subplot(gs3[0, 1])
    axM3.set_facecolor("#000000")
    axM3.set_xticks([]); axM3.set_yticks([])
    for spine in axM3.spines.values():
        spine.set_visible(False)

    axH3 = fig3.add_subplot(gs3[0, 2])
    im3 = axH3.imshow(Ht, aspect="auto", cmap="coolwarm", vmin=0, vmax=vmax,
                      interpolation="nearest")
    axH3.yaxis.tick_right()
    axH3.yaxis.set_label_position("right")
    axH3.set_yticks(range(len(feat_idx)))
    axH3.set_yticklabels(ylabels, fontproperties=ss.kf(9, bold=True))
    axH3.set_xticks([n_med / 2 - 0.5,
                     n_med + n_fw / 2 - 0.5,
                     n_med + n_fw])
    axH3.set_xticklabels([f"ours (v=256)", f"FW", "base"],
                         fontproperties=ss.kf(11, bold=True))
    axH3.axvline(n_med - 0.5,        color="white", linewidth=2.0)
    axH3.axvline(n_med + n_fw - 0.5, color="white", linewidth=2.0)
    axH3.axhline(K_PER_SIDE - 0.5,     color="white", linewidth=2.0)
    axH3.axhline(2 * K_PER_SIDE - 0.5, color="white", linewidth=2.0)
    # No left-margin group labels here (would collide with the divider).
    # Instead, embed them inside the heatmap as small white labels.
    for y_data, txt, col in [
        (K_PER_SIDE / 2 - 0.5,        "shared (math)", "white"),
        (1.5 * K_PER_SIDE - 0.5,      "ours-specific", "white"),
        (2.5 * K_PER_SIDE - 0.5,      "FW-specific",   "white"),
    ]:
        axH3.text(0.5, y_data, txt, ha="left", va="center",
                  fontproperties=ss.kf(10, bold=True), color=col,
                  bbox=dict(facecolor="black", alpha=0.55, pad=1.5,
                            edgecolor="none"))
    cbar3 = fig3.colorbar(im3, ax=axH3, pad=0.30, fraction=0.022)
    cbar3.set_label("SAE feature mean activation", fontproperties=ss.kf(9, bold=True))
    ss.save(fig3, os.path.join(figd, "behavioral_and_sae.png"), cap_kr=None)
    print(f"  saved figures/behavioral_and_sae.{{png,pdf}}")

    # ---- update metadata ----
    behavioural_meta = dict(
        n_problems=int(n_problems),
        ari_beh_vs_truth=float(ari_beh),
        nmi_beh_vs_truth=float(nmi_beh),
        sil_beh=float(sil_beh),
        per_group_mean_acc={
            g: float(beh[blabs == g].mean(0).mean()) if (blabs == g).any() else None
            for g in ["base", "medium", "fw"]
        },
    )
    meta["behavioural"] = behavioural_meta
    with open(os.path.join(root, "data", "medium_only_metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  updated data/medium_only_metrics.json")


if __name__ == "__main__":
    main()
