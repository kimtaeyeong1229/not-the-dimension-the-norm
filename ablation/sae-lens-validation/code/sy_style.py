"""
sy/-style plotting helper.  Mirrors sy/common.py conventions:
  - colours: FW=#d62728 red,  TL configs = blue gradient,
             base = black,  marker: base="*", fw="^", TL=o.
  - Korean Noto Sans CJK font for all matplotlib text (title/axes/legend).
  - save() places caption below the figure box (y<0) and tight-crops
    with bbox_inches="tight" -- preserves 3D / multi-panel layouts.
  - kf(size) returns a FontProperties for inline Korean text.
"""
from __future__ import annotations
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties


# Path to Noto Sans CJK on Debian/Ubuntu (apt: fonts-noto-cjk).  Fall back
# to default if missing -- text will render but Korean glyphs may be empty.
KFONT      = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
KFONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
for _p in (KFONT, KFONT_BOLD):
    if os.path.exists(_p):
        try:
            fm.fontManager.addfont(_p)
        except Exception:
            pass
if os.path.exists(KFONT):
    matplotlib.rcParams["font.family"] = FontProperties(fname=KFONT).get_name()
matplotlib.rcParams["axes.unicode_minus"] = False


def kf(size: int = 12, bold: bool = False) -> FontProperties:
    f = KFONT_BOLD if (bold and os.path.exists(KFONT_BOLD)) else KFONT
    if os.path.exists(f):
        return FontProperties(fname=f, size=size)
    return FontProperties(size=size, weight=("bold" if bold else "normal"))


# ----- sy/fig_behavior_tsne palette (Ours = tab:blue, FW = tab:orange) -----
C_FW   = "#ff7f0e"     # tab:orange  (sy/fig_behavior_tsne FW dots)
C_OURS = "#1f77b4"     # tab:blue    (sy/fig_behavior_tsne ours dots)
C_BASE = "#000000"

TL_CFGS = ["ultra_tiny", "tiny", "small", "medium", "large"]
# all TL configs use the single "ours" blue, matching fig_behavior_tsne
CFG_COLOR = {c: C_OURS for c in TL_CFGS}
CFG_COLOR.update({"fw": C_FW, "base": C_BASE})

# All non-base points are circles, matching fig_behavior_tsne
CFG_MARKER = {"base": "*"}
CFG_LABEL  = {"ultra_tiny": "ours (v=4)",
              "tiny":       "ours (v=16)",
              "small":      "ours (v=56)",
              "medium":     "ours (v=256)",
              "large":      "ours (v=1024)",
              "fw":         "FW",
              "base":       "base"}


def scatter_methods(ax, Z, labels, only=None, size_o=70, size_base=220):
    """fig_behavior_tsne-style scatter: ours = blue ●, FW = orange ●,
    base = black ★.  No edge stroke, alpha 0.85, single uniform size.
    """
    iter_order = only if only is not None else (["base"] + TL_CFGS + ["fw"])
    for cfg in iter_order:
        m = labels == cfg
        if not m.any():
            continue
        s = size_base if cfg == "base" else size_o
        ax.scatter(Z[m, 0], Z[m, 1],
                   s=s, c=CFG_COLOR[cfg],
                   marker=CFG_MARKER.get(cfg, "o"),
                   alpha=0.85,
                   edgecolors="none", linewidths=0,
                   label=CFG_LABEL.get(cfg, cfg),
                   zorder=4 if cfg == "base" else 2)


def legend(ax, loc="best", size=8):
    leg = ax.legend(loc=loc, fontsize=size, frameon=True,
                    prop=kf(size))
    leg.get_frame().set_alpha(0.8)
    return leg


def save(fig, out_path: str, cap_kr: str | None = None, cap_size: int = 10,
         dpi: int = 160, pdf: bool = True):
    """Mirror of sy/common.save -- caption placed below figure (y<0) and
    tight-cropped.  Saves both PNG and PDF when pdf=True."""
    if cap_kr:
        fig.text(0.5, -0.015, cap_kr, ha="center", va="top",
                 fontproperties=kf(cap_size), wrap=True, linespacing=1.55)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                pad_inches=0.32, facecolor="white")
    if pdf and out_path.endswith(".png"):
        fig.savefig(out_path[:-4] + ".pdf",
                    bbox_inches="tight", pad_inches=0.32, facecolor="white")
    plt.close(fig)
    return out_path
