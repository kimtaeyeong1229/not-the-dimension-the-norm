import glob, json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root, out = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 50

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.labelweight": "bold",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.6,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})

MODELS = [
    ("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    ("Qwen2.5-3B-Instruct", "Qwen2.5-3B"),
    ("Llama-3.2-3B-Instruct", "LLaMA-3.2-3B"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("Mistral-7B-Instruct-v0.1", "Mistral-7B-v0.1"),
    ("Llama-3.1-8B-Instruct", "LLaMA-3.1-8B"),
]
TEST_N = {"gsm8k": 1319, "math500": 300, "olympiadbench": 474, "countdown": 300, "mbpp": 764, "rocstories": 19633, "uspto50k": 4902}


def acc(v):
    return v if isinstance(v, (int, float)) else v["accuracy"]


def at_k(o):
    return {int(k): acc(v) for k, v in o["ensemble_results"].items()}[K]


cells = {}
for f in glob.glob(f"{root}/results/main/*/results.json"):
    d = json.load(open(f))
    name, bench = f.split("/")[-2].rsplit("_", 1)
    cells[(name, bench)] = (d["base_test_accuracy"], at_k(d["tinylora_randopt"]["tiny"]), at_k(d["fullweight_randopt"]))
assert len(cells) == 49

fig, ax = plt.subplots(figsize=(3.414, 2.623))
order = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct",
         "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.1"]
ticks = ["0.5B", "1.5B", "3B", "7B", "3B", "8B", "7B"]
xs = np.array([0, 1, 2, 3, 4.3, 5.3, 6.6])
w = 0.27
series = [("Base", "#f4c6c1", 0), ("Subspace (ours)", "#3a4e7e", 1), ("Full-Weight", "#b4e2d7", 2)]
for j, (lab, col, idx) in enumerate(series):
    vals = [cells[(m, "gsm8k")][idx] for m in order]
    ax.bar(xs + (j - 1) * w, vals, w, color=col, edgecolor="#1b2440" if idx == 1 else "none", linewidth=0.6 if idx == 1 else 0, label=lab, zorder=3)
for x in (3.65, 5.95):
    ax.axvline(x, color="0.5", ls="--", lw=0.8, zorder=1)
ax.set_xticks(xs)
ax.set_xticklabels(ticks, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.yaxis.grid(True, ls="--", lw=0.5, color="0.75", zorder=0)
ax.set_ylabel("GSM8K Accuracy")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(-0.55, 7.15)
for lo, hi, name in ((0, 3, "Qwen2.5"), (4.3, 5.3, "LLaMA-3"), (6.6, 6.6, "Mistral")):
    y = -0.16
    ax.annotate("", xy=(lo - 0.3, y), xytext=(hi + 0.3, y), xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"),
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6), annotation_clip=False)
    for x in (lo - 0.3, hi + 0.3):
        ax.annotate("", xy=(x, y), xytext=(x, y + 0.03), xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6), annotation_clip=False)
    ax.text((lo + hi) / 2, y - 0.035, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, fontweight="bold", color="0.35")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(out, "fig0_scale.pdf"))
plt.close(fig)

hws = sorted(1.96 * math.sqrt(t * (1 - t) / TEST_N[b]) for (m, b), (_, t, _) in cells.items())
med_hw = hws[len(hws) // 2]
fig, ax = plt.subplots(figsize=(3.3, 3.15))
lim = np.array([0, 1])
ax.fill_between(lim, lim - med_hw, lim + med_hw, color="0.88", lw=0, zorder=0)
ax.plot(lim, lim, color="0.35", lw=0.9, ls="--", zorder=1)
style = [("o", "#1f77b4"), ("s", "#ff9f1a"), ("^", "#2ca02c"), ("D", "#d95f02"), ("v", "#e377c2"), ("+", "#56b4e9"), ("x", "#000000")]
for (m, lab), (mk, col) in zip(MODELS, style):
    pts = [(fw, t) for (mm, b), (_, t, fw) in cells.items() if mm == m]
    x, y = zip(*pts)
    if mk in ("+", "x"):
        ax.scatter(x, y, s=14, marker=mk, color=col, linewidths=0.8, label=lab, zorder=3)
    else:
        ax.scatter(x, y, s=16, marker=mk, facecolors=col, edgecolors="white", linewidths=0.3, label=lab, zorder=3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xlabel("Full-Weight RandOpt Accuracy")
ax.set_ylabel("Subspace (Tiny) Accuracy")
ax.legend(loc="upper left", fontsize=6.2, handletextpad=0.2, borderaxespad=0.4, labelspacing=0.25, framealpha=1.0, edgecolor="0.7")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(out, "fig2_parity.pdf"))
plt.close(fig)
print(f"median binomial half-width {med_hw * 100:.1f} pts")
