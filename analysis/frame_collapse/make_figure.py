import ast, collections, json, os, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]
ref_label = sys.argv[3] if len(sys.argv) > 3 else "SVD (ref.)"
SEEDS = (42, 1, 2)
SIGMAS = (0.01, 0.05, 0.1, 0.5, 1.0)


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def from_scores(scores):
    by = collections.defaultdict(list)
    for c in lit(scores):
        by[float(c["sigma"])].append(c["score"])
    return [st.mean(by[s]) for s in SIGMAS]


def svd_curve(seed):
    d = json.load(open(f"{root}/results/ablation/train_split_sensitivity/n200_seed{seed}/Qwen2.5-0.5B-Instruct_gsm8k/results.json"))
    stats = lit(d["tinylora_randopt"]["tiny"]["sigma_stats"])
    return [stats[str(s)]["mean"] if str(s) in stats else stats[s]["mean"] for s in SIGMAS]


def arm_curve(arm, seed):
    d = json.load(open(f"{root}/results/ablation/norm_matched_control/full_{arm}_seed{seed}/results.json"))
    return from_scores(d["all_scores"])


def mean_curve(curves):
    return [st.mean(v) for v in zip(*curves)]


curves = {
    "svd": mean_curve([svd_curve(s) for s in SEEDS]),
    "global": mean_curve([arm_curve("global", s) for s in SEEDS]),
    "per_module": mean_curve([arm_curve("per_module", s) for s in SEEDS]),
    "m_only": mean_curve([arm_curve("m_only", s) for s in SEEDS]),
}
for k, v in curves.items():
    print(k, " ".join(f"{x:.3f}" for x in v))

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 9, "axes.labelweight": "bold",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})
series = [
    ("global", r"R2 (global $\alpha$)", "#0072B2", "s"),
    ("per_module", r"R2 (per-module $\alpha$)", "#009E73", "^"),
    ("m_only", r"R3 ($M$-only)", "#56B4E9", "D"),
    ("svd", ref_label, "#D55E00", "o"),
]
fig, ax = plt.subplots(figsize=(3.3, 2.4))
x = list(range(len(SIGMAS)))
handles = {}
for key, label, color, marker in series:
    (h,) = ax.plot(x, [round(v, 3) for v in curves[key]], color=color, marker=marker, lw=1.4, ms=4, label=label)
    handles[key] = h
ax.set_xticks(x)
ax.set_xticklabels([f"{s:g}" if s < 1 else "1.0" for s in SIGMAS])
ax.grid(True, color="0.69", alpha=0.35, lw=0.35)
ax.set_axisbelow(True)
ax.set_xlabel(r"Perturbation Scale $\mathbf{\sigma}$")
ax.set_ylabel("Mean Candidate Train Score")
order = ["svd", "global", "per_module", "m_only"]
ax.legend([handles[k] for k in order], [h.get_label() for h in (handles[k] for k in order)],
          loc="lower left", fancybox=False, edgecolor="0.6", framealpha=1.0,
          handletextpad=0.3, labelspacing=0.3, borderpad=0.4)
fig.subplots_adjust(left=34.64 / 237.6, right=235.2 / 237.6, bottom=30.68 / 172.8, top=170.248343 / 172.8)
fig.savefig(os.path.join(out, "fig3_collapse.pdf"))
