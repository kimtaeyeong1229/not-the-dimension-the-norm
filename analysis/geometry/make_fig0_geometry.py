# Fig.0 (page 1, one column): frames are unrelated, yet accuracy is the same
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = "/workspace/paper/latex/figs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "axes.labelweight": "bold",
    "legend.fontsize": 6.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.linewidth": 0.35, "grid.alpha": 0.35,
    "legend.frameon": True, "legend.framealpha": 1.0,
    "legend.edgecolor": "0.6", "legend.facecolor": "white", "legend.fancybox": False,
})
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]

recs = json.load(open(os.path.join(HERE, "grassmann_per_module.json")))
groups = [(128, OI[3], "o"), (896, OI[0], "s"), (4864, OI[2], "^")]

fig = plt.figure(figsize=(3.3, 1.62))
gs = fig.add_gridspec(1, 2, width_ratios=[1.58, 1.0], wspace=0.46)

# ── (a) per-module geodesic distance distribution (relative to theoretical max) ──
ax = fig.add_subplot(gs[0])
bins = np.linspace(0.855, 1.005, 31)
stacks = [[r["d_ratio"] for r in recs if r["m"] == m] for m, _, _ in groups]
ax.hist(stacks, bins=bins, stacked=True,
        color=[c for _, c, _ in groups], label=[f"$m={m}$" for m, _, _ in groups],
        edgecolor="white", linewidth=0.3, zorder=3)
ax.axvline(1.0, ls="--", lw=1.0, color="0.35", zorder=4)
ax.set_xlim(0.855, 1.02); ax.set_xticks([0.88, 0.94, 1.00])
ax.set_xlabel("$D_\\mathrm{geo}/D_\\max$")
ax.set_ylabel("Modules")
ax.legend(loc="upper left", handletextpad=0.35, borderaxespad=0.18,
          labelspacing=0.15, handlelength=0.9, borderpad=0.3)

# ── (b) accuracy per frame ──
ax2 = fig.add_subplot(gs[1])
names = ["Base", "R1", "R2", "R3"]
acc   = [.484, .486, .487, .488]
err   = [.007, .006, .006, .004]
svd   = [True, True, False, False]
x = np.arange(4)
ax2.axhline(.4337, ls=":", lw=1.0, color="0.35", zorder=1)
for i in range(4):
    ax2.errorbar(x[i], acc[i], yerr=err[i], fmt="o",
                 ms=5.0, mfc="#333333" if svd[i] else "white",
                 mec="#333333", mew=1.1, ecolor="#333333",
                 elinewidth=1.1, capsize=2.4, zorder=3)
ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=45, ha="right")
ax2.set_xlim(-0.5, 3.5); ax2.set_ylim(.415, .512)
ax2.set_yticks([.42, .45, .48, .51])
ax2.set_ylabel("Accuracy")

fig.subplots_adjust(left=0.115, right=0.995, top=0.965, bottom=0.235)
fig.savefig(f"{OUT}/fig0_geometry.pdf")
fig.savefig(f"{OUT}/fig0_geometry.png", dpi=220)
print("saved fig0_geometry")
