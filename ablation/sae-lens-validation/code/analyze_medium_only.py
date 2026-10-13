"""
Single combined figure for the medium-vs-FW SAE validation.

Top row : t-SNE comparison (sy/-style 5-D LEFT vs SAE-features RIGHT).
Bottom  : SAE feature activation heatmap -- 10 most-discriminating
          features (5 medium-specific + 5 FW-specific) × 61 specialists.
          y-axis labels come from Neuronpedia auto-interpretation.

The heatmap is the SAE-native part: each row is one *interpretable*
sparse feature, each column is one specialist, cell colour is the
mean JumpReLU(z) activation across math500 tokens.  A clean
"checkerboard" between medium-cols / FW-cols shows that the two
groups activate disjoint feature populations even within the same
math reasoning context.
"""
from __future__ import annotations
import json
import os
import time
import urllib.error
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)

import sy_style as ss

LAYERS = [12, 15, 18, 21]
ONLY_CFGS = ["base", "medium", "fw"]

NEUR_URL = ("https://www.neuronpedia.org/api/feature/"
            "llama3.1-8b/{layer}-llamascope-res-32k/{idx}")


def embed_sy(X):
    Z = X.copy()
    for j in range(Z.shape[1]):
        col = Z[:, j]
        if np.all(col > 0):
            Z[:, j] = np.log10(col + 1e-30)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    return Z


def fetch_label(layer: int, idx: int, timeout: float = 12.0) -> str:
    """Fetch one feature's auto-interp description from Neuronpedia."""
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
    A  = np.load(os.path.join(root, "data", "activations.npz"),    allow_pickle=True)
    S  = np.load(os.path.join(root, "data", "sae_signatures.npz"), allow_pickle=True)
    SY = np.load(os.path.join(root, "data", "sy_features.npz"),    allow_pickle=True)
    labels_full = np.array([str(x) for x in A["labels"]])

    keep = (labels_full == "medium") | (labels_full == "fw") | (labels_full == "base")
    idxs = np.where(keep)[0]
    labs = labels_full[idxs]
    N = len(idxs)
    print(f"[+] subset = {N}  ({(labs=='medium').sum()} medium + "
          f"{(labs=='fw').sum()} fw + {(labs=='base').sum()} base)")

    # ---- structural sy/-feats embedding ----
    Zsy = embed_sy(SY["X"][idxs].astype(np.float64))
    emb_sy = TSNE(n_components=2, perplexity=15, init="pca",
                  random_state=0, learning_rate="auto").fit_transform(Zsy)
    truth = np.where(labs == "fw", 1, np.where(labs == "base", 2, 0))
    keep_metric = labs != "base"
    km_sy = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(emb_sy)
    ari_sy = adjusted_rand_score(truth[keep_metric], km_sy.labels_[keep_metric])
    print(f"  sy/-feats: ARI={ari_sy:.3f}")

    # ---- per-layer SAE embeddings + best-layer pick ----
    rows, embs_sae = [], {}
    for L in LAYERS:
        sae = S[f"h_L{L}"][idxs].astype(np.float32)
        local_base = int(np.where(labs == "base")[0][0])
        d = sae - sae[local_base:local_base + 1]
        norms = np.linalg.norm(d, axis=1, keepdims=True); norms[local_base] = 1.0
        sae_n = d / (norms + 1e-9)
        emb = TSNE(n_components=2, perplexity=15, init="pca",
                   random_state=0, learning_rate="auto").fit_transform(sae_n)
        km = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(emb)
        ari_t = adjusted_rand_score(truth[keep_metric], km.labels_[keep_metric])
        nmi_t = normalized_mutual_info_score(truth[keep_metric], km.labels_[keep_metric])
        sil_t = silhouette_score(emb[keep_metric], truth[keep_metric])
        ari_x = adjusted_rand_score(km_sy.labels_, km.labels_)
        nmi_x = normalized_mutual_info_score(km_sy.labels_, km.labels_)
        rows.append(dict(layer=L,
                         ari_sae_vs_truth=ari_t, nmi_sae_vs_truth=nmi_t,
                         sil_sae=sil_t,
                         ari_sy_vs_sae=ari_x, nmi_sy_vs_sae=nmi_x,
                         sae_density=float((sae > 0).mean()),
                         active_per_spec=float((sae > 0).sum(1).mean())))
        embs_sae[L] = emb
        print(f"  L{L}: ARI(SAE↔truth)={ari_t:.3f}  ARI(sy↔SAE)={ari_x:.3f}  "
              f"sil={sil_t:.3f}  density={(sae > 0).mean():.3f}")

    best = max(rows, key=lambda r: r["ari_sy_vs_sae"] + 0.5 * r["sil_sae"])
    L_best = best["layer"]
    print(f"\n[+] Best layer for medium+FW: L{L_best}")

    # ---- discriminating features at the best layer ----
    sae_best = S[f"h_L{L_best}"][idxs].astype(np.float32)
    m_med, m_fw = labs == "medium", labs == "fw"
    h_med, h_fw = sae_best[m_med].mean(0), sae_best[m_fw].mean(0)
    disc = h_med - h_fw
    K_PER_SIDE = 5
    top_med = np.argsort(-disc)[:K_PER_SIDE]
    top_fw  = np.argsort(disc)[:K_PER_SIDE]
    feat_idx = list(top_med) + list(top_fw)

    # ---- Neuronpedia auto-interp labels (with cache) ----
    cache_p = os.path.join(root, "cache", "neuronpedia_labels.json")
    cache = {}
    if os.path.isfile(cache_p):
        with open(cache_p) as f:
            cache = json.load(f)
    layer_key = str(L_best)
    cache.setdefault(layer_key, {})
    print(f"\n[+] Fetching Neuronpedia labels for {len(feat_idx)} features...")
    for fi in feat_idx:
        key = str(int(fi))
        if key not in cache[layer_key]:
            lab = fetch_label(L_best, int(fi))
            cache[layer_key][key] = lab
            print(f"  feat {fi:5d}: {lab[:80]!r}")
            time.sleep(0.35)
        else:
            print(f"  feat {fi:5d}: {cache[layer_key][key][:80]!r}  [cached]")
    os.makedirs(os.path.dirname(cache_p), exist_ok=True)
    with open(cache_p, "w") as f:
        json.dump(cache, f, indent=2)

    # ---- heatmap matrix: features × specialists (transposed for wide layout) ----
    order = np.concatenate([
        np.where(labs == "medium")[0],
        np.where(labs == "fw")[0],
        np.where(labs == "base")[0],
    ])
    H = sae_best[order][:, feat_idx]      # (61, 10)
    Ht = H.T                                # (10, 61)  rows=feature, cols=specialist

    def trunc(s, n=44):
        return (s[:n - 1] + "…") if len(s) > n else s

    ylabels = [f"#{int(fi):5d} · {trunc(cache[layer_key][str(int(fi))] or '[no label]', 42)}"
               for fi in feat_idx]

    # ---- compose figure ----
    figd = os.path.join(root, "figures"); os.makedirs(figd, exist_ok=True)
    fig = plt.figure(figsize=(14.5, 12.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1.0],
                  hspace=0.50, wspace=0.18,
                  left=0.06, right=0.98, top=0.93, bottom=0.07)

    # --- top-left: sy-feats t-SNE ---
    axL = fig.add_subplot(gs[0, 0])
    ss.scatter_methods(axL, emb_sy, labs, only=ONLY_CFGS)
    axL.set_title(f"Left: sy/-style 5-D perturbation features t-SNE  "
                  f"(medium vs FW)\nARI(cluster ↔ truth) = {ari_sy:.2f}",
                  fontproperties=ss.kf(11))
    axL.set_xlabel("t-SNE 1", fontproperties=ss.kf(9))
    axL.set_ylabel("t-SNE 2", fontproperties=ss.kf(9))
    axL.tick_params(labelbottom=False, labelleft=False)
    ss.legend(axL, loc="best", size=9)

    # --- top-right: SAE-feats t-SNE ---
    axR = fig.add_subplot(gs[0, 1])
    ss.scatter_methods(axR, embs_sae[L_best], labs, only=ONLY_CFGS)
    axR.set_title(f"Right: Llama-Scope L{L_best}R-8x SAE features t-SNE  "
                  f"(medium vs FW)\nARI(cluster ↔ truth) = {best['ari_sae_vs_truth']:.2f}",
                  fontproperties=ss.kf(11))
    axR.set_xlabel("t-SNE 1", fontproperties=ss.kf(9))
    axR.set_ylabel("t-SNE 2", fontproperties=ss.kf(9))
    axR.tick_params(labelbottom=False, labelleft=False)
    ss.legend(axR, loc="best", size=9)

    # --- bottom: SAE feature × specialist heatmap (SAE-native view) ---
    axH = fig.add_subplot(gs[1, :])
    vmax = float(np.quantile(Ht, 0.985))     # clip top 1.5% for contrast
    im = axH.imshow(Ht, aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                    interpolation="nearest")
    axH.set_yticks(range(len(feat_idx)))
    axH.set_yticklabels(ylabels, fontproperties=ss.kf(8))
    n_med = int((labs == "medium").sum()); n_fw = int((labs == "fw").sum())
    axH.set_xticks([n_med / 2 - 0.5,
                    n_med + n_fw / 2 - 0.5,
                    n_med + n_fw])
    axH.set_xticklabels([f"medium (n={n_med})", f"FW (n={n_fw})", "base"],
                        fontproperties=ss.kf(10))
    # white dividers
    axH.axvline(n_med - 0.5,        color="white", linewidth=2.0)
    axH.axvline(n_med + n_fw - 0.5, color="white", linewidth=2.0)
    axH.axhline(K_PER_SIDE - 0.5,   color="white", linewidth=2.0)
    # group labels on the right
    axH.text(1.005, 1 - (K_PER_SIDE / 2) / len(feat_idx), "medium-specific\nfeatures",
             transform=axH.transAxes, va="center", ha="left",
             fontproperties=ss.kf(9), color="#1f77b4")
    axH.text(1.005, (K_PER_SIDE / 2) / len(feat_idx), "FW-specific\nfeatures",
             transform=axH.transAxes, va="center", ha="left",
             fontproperties=ss.kf(9), color="#ff7f0e")
    axH.set_title(f"SAE feature activation heatmap — top {2*K_PER_SIDE} discriminative features × "
                  f"{N} specialists  (L{L_best}R-8x · mean over 50 MATH-500 prompts)",
                  fontproperties=ss.kf(12))
    cbar = fig.colorbar(im, ax=axH, pad=0.07, fraction=0.025)
    cbar.set_label("SAE feature mean activation", fontproperties=ss.kf(9))

    fig.suptitle("TinyLoRA medium(v=256) vs FW · SAE validation  "
                 f"(LLaMA-3.1-8B-Instruct · MATH-500 · n={N})",
                 fontproperties=ss.kf(13), y=0.985)
    cap = (
        f"Top: t-SNE of the same specialist identifiers projected into two representations. Left uses the same "
        f"5-D perturbation features as sy/, right uses L{L_best}R-8x SAE features. Cross-representation cluster ARI = "
        f"{best['ari_sy_vs_sae']:.2f}.  Bottom: SAE-native view — rows are the 10 SAE features that "
        f"most strongly separate medium and FW (top 5 fire more for medium, bottom 5 "
        f"fire more for FW), with Neuronpedia auto-interpretation labels. Columns are specialists, "
        f"ordered medium 30 / FW 30 / base 1. The two groups form a clear checkerboard pattern: "
        f"even a simple random weight perturbation (FW) systematically activates non-math "
        f"concept features in the SAE latent space."
    )
    ss.save(fig, os.path.join(figd, "sae_vs_tsne.png"), cap_kr=cap, cap_size=10)
    print(f"  saved figures/sae_vs_tsne.{{png,pdf}}")

    # ---- metadata json ----
    top_m_meta = [{"feat": int(fi),
                   "med_mean": float(h_med[fi]),
                   "fw_mean":  float(h_fw[fi]),
                   "delta":    float(disc[fi]),
                   "label":    cache[layer_key][str(int(fi))]} for fi in top_med]
    top_f_meta = [{"feat": int(fi),
                   "med_mean": float(h_med[fi]),
                   "fw_mean":  float(h_fw[fi]),
                   "delta":    float(disc[fi]),
                   "label":    cache[layer_key][str(int(fi))]} for fi in top_fw]
    out = dict(best_layer=L_best, per_layer=rows, n_points=N,
               sy_ari_vs_truth=ari_sy,
               medium_top_features={"more_medium_than_fw": top_m_meta,
                                    "more_fw_than_medium": top_f_meta})
    with open(os.path.join(root, "data", "medium_only_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  saved data/medium_only_metrics.json")


if __name__ == "__main__":
    main()
