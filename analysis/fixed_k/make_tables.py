import json, glob, math, sys, statistics as st

root = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "50"

MODELS = [
    ("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    ("Qwen2.5-3B-Instruct", "Qwen2.5-3B"),
    ("Llama-3.2-3B-Instruct", "LLaMA-3.2-3B"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("Mistral-7B-Instruct-v0.1", "Mistral-7B-v0.1"),
    ("Llama-3.1-8B-Instruct", "LLaMA-3.1-8B"),
]
PARITY_ORDER = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "LLaMA-3.2-3B", "Mistral-7B-v0.1", "LLaMA-3.1-8B"]
BENCH = [("gsm8k", "GSM8K"), ("math500", "MATH-500"), ("olympiadbench", "OlympiadBench"), ("countdown", "Countdown"),
         ("mbpp", "MBPP"), ("rocstories", "ROCStories"), ("uspto50k", "USPTO-50K")]
TEST_N = {"gsm8k": 1319, "math500": 300, "olympiadbench": 474, "countdown": 300, "mbpp": 764, "rocstories": 19633, "uspto50k": 4902}
CAPS = ["ultra_tiny", "tiny", "small", "medium", "large"]


def acc(v):
    return v if isinstance(v, (int, float)) else v["accuracy"]


def pick(o):
    er = {int(k): acc(v) for k, v in o["ensemble_results"].items()}
    return max(er.values()) if mode == "best" else er[int(mode)]


def load():
    cells = {}
    for f in glob.glob(f"{root}/results/main/*/results.json"):
        d = json.load(open(f))
        name, bench = f.split("/")[-2].rsplit("_", 1)
        row = {"base": d["base_test_accuracy"], "fw": pick(d["fullweight_randopt"])}
        for c in CAPS:
            row[c] = pick(d["tinylora_randopt"][c])
        cells[(name, bench)] = row
    return cells


def find(cells, model):
    hits = [k for k in cells if k[0].startswith(model.split("-Instruct")[0])]
    return hits


def fmt(x):
    return f"{x:.3f}"[1:] if x < 1 else f"{x:.3f}"


def table3(cells):
    out = []
    wins_any = wins_tiny = wins_fw = 0
    gaps = []
    for model, label in MODELS:
        out.append(f"\\multirow{{7}}{{*}}{{{label}}}")
        for b, blabel in BENCH:
            key = next(k for k in cells if k[1] == b and k[0].replace("-Instruct", "").startswith(model.replace("-Instruct", "")))
            r = cells[key]
            vals = [round(r[c], 3) for c in CAPS] + [round(r["fw"], 3)]
            order = sorted(set(vals), reverse=True)
            best = order[0]
            second = order[1] if len(order) > 1 else None
            cols = []
            for v in vals:
                s = fmt(v)
                if v == best:
                    s = f"\\textbf{{{s}}}"
                elif v == second:
                    s = f"\\underline{{{s}}}"
                cols.append(s)
            wins_any += max(vals[:5]) >= vals[5]
            wins_tiny += vals[1] >= vals[5]
            wins_fw += vals[5] >= max(vals[:5])
            gaps.append(abs(r["tiny"] - r["fw"]) * 100)
            out.append(f" & {blabel:13s} & {fmt(round(r['base'], 3))} & " + " & ".join(cols) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    print("\n".join(out))
    print(f"% any-capacity wins or ties {wins_any}/49, full-weight wins or ties {wins_fw}/49")
    print(f"% tiny wins or ties {wins_tiny}/49, median |tiny-fw| {st.median(gaps):.2f} pts")


def table2(cells):
    per = {}
    for (name, bench), r in cells.items():
        label = next(l for m, l in MODELS if name.replace("-Instruct", "").startswith(m.replace("-Instruct", "")))
        p = r["tiny"]
        hw = 1.96 * math.sqrt(p * (1 - p) / TEST_N[bench]) * 100
        per.setdefault(label, []).append(((r["tiny"] - r["fw"]) * 100, hw, bench))
    allg = []
    allhw = []
    for label in PARITY_ORDER:
        g = [x[0] for x in per[label]]
        hw = [x[1] for x in per[label]]
        allg += g
        allhw += hw
        print(f"{label:15s} & ${st.mean(g):+.2f}$ & $\\pm{st.mean(hw):.1f}$ \\\\")
    n = len(allg)
    m = st.mean(allg)
    se = st.stdev(allg) / math.sqrt(n)
    neg = sum(x < 0 for x in allg)
    pos = sum(x > 0 for x in allg)
    k = min(neg, pos)
    sp = min(1, 2 * sum(math.comb(neg + pos, i) for i in range(k + 1)) / 2 ** (neg + pos))
    print(f"% all: mean {m:+.2f} t={m / se:+.2f} CI [{m - 2.01 * se:+.2f},{m + 2.01 * se:+.2f}] trails {neg} leads {pos} tie {n - neg - pos} sign p={sp:.1e} median hw {st.median(allhw):.1f} max hw {max(allhw):.1f} min hw {min(allhw):.1f}")
    ns = [g for lab in per for g, h, b in per[lab] if b not in ("rocstories", "uspto50k")]
    print(f"% non-saturated {len(ns)} cells mean {st.mean(ns):+.2f}  worst {min(allg):+.2f}")


cells = load()
assert len(cells) == 49, len(cells)
table2(cells)
table3(cells)


def capacity(cells):
    d = [(r["ultra_tiny"] - r["large"]) * 100 for r in cells.values()]
    n = len(d)
    m = st.mean(d)
    se = st.stdev(d) / math.sqrt(n)
    print(f"% utiny-large: mean {m:+.2f} t={m / se:+.2f} CI [{m - 2.01 * se:+.2f},{m + 2.01 * se:+.2f}]")
    means = {c: st.mean(r[c] for r in cells.values()) * 100 for c in CAPS}
    print("% capacity means " + " ".join(f"{c}={v:.1f}" for c, v in means.items()) + f" spread {max(means.values()) - min(means.values()):.2f}")


capacity(cells)


def perk(root):
    rows = []
    for model, label in MODELS:
        for b, blabel in BENCH:
            f = glob.glob(f"{root}/results/main/{model}_{b}/results.json")[0]
            d = json.load(open(f))
            ti = {int(k): acc(v) for k, v in d["tinylora_randopt"]["tiny"]["ensemble_results"].items()}
            fw = {int(k): acc(v) for k, v in d["fullweight_randopt"]["ensemble_results"].items()}
            tv = [ti[k] for k in sorted(ti)]
            fv = [fw[k] for k in sorted(fw)]
            cols = " & ".join(f"{fmt(round(x, 3))} & {fmt(round(y, 3))}" for x, y in zip(tv, fv))
            rows.append(f"{label} & {blabel} & {cols} \\\\")
    print("\n".join(rows))


if len(sys.argv) > 3 and sys.argv[3] == "perk":
    perk(root)


def compact(cells):
    out = []
    for model, label in MODELS:
        cols = []
        for b, _ in BENCH:
            key = next(k for k in cells if k[1] == b and k[0].replace("-Instruct", "").startswith(model.replace("-Instruct", "")))
            r = cells[key]
            t, f = round(r["tiny"], 3), round(r["fw"], 3)
            ts, fs = fmt(t), fmt(f)
            if t >= f:
                ts = f"\\textbf{{{ts}}}"
            if f >= t:
                fs = f"\\textbf{{{fs}}}"
            cols.append(f"{fmt(round(r['base'], 3))} & {ts} & {fs}")
        out.append(f"{label} & " + " & ".join(cols) + " \\\\")
    print("\n".join(out))


if len(sys.argv) > 3 and sys.argv[3] == "compact":
    compact(cells)
