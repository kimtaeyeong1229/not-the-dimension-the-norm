import ast, collections, glob, json, math, statistics as st, sys

root = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 50
MID, WINDOW = 0.05, (0.01, 0.05, 0.1)
MODELS = [("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"), ("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"), ("Qwen2.5-3B-Instruct", "Qwen2.5-3B"),
          ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"), ("Llama-3.2-3B-Instruct", "LLaMA-3.2-3B"), ("Mistral-7B-Instruct-v0.1", "Mistral-7B-v0.1"),
          ("Llama-3.1-8B-Instruct", "LLaMA-3.1-8B")]
TASKS = ["gsm8k", "mbpp", "countdown", "math500", "olympiadbench", "rocstories", "uspto50k"]


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def geo(v):
    return math.exp(st.mean(math.log(x) for x in v))


cells = {}
for model, _ in MODELS:
    for task in TASKS:
        t = json.load(open(f"{root}/results/main/{model}_{task}/results.json"))["tinylora_randopt"]["tiny"]
        if "sigma_stats" in t:
            cells[(model, task)] = (lit(t["sigma_stats"]), lit(t["top_k"]))

regret, star, share = {}, collections.defaultdict(list), collections.Counter()
for key, (stats, top) in cells.items():
    best = {float(s): v["max"] for s, v in stats.items() if float(s) in WINDOW}
    regret[key] = (max(best.values()) - best[MID]) * 100
    sig = [c["sigma"] for c in top[:K]]
    star[key[1]].append(st.median(sig))
    share.update(sig)

g = sorted(regret.values())
n = len(g)
q = lambda p: g[min(n - 1, int(round(p * (n - 1))))]
print(f"cells {n}, K={K}")
print(f"fixed sigma={MID} regret vs best in-window sigma (train max, pts): median {st.median(g):.2f}, "
      f"p75 {q(.75):.2f}, p90 {q(.9):.2f}, max {max(g):.2f}, zero {sum(x < 1e-9 for x in g)}")
worst = max(regret, key=regret.get)
print(f"worst cell {worst[0]} / {worst[1]}: {regret[worst]:.1f}")
print("sigma* (geometric mean over models of the median sigma of the top-K): " +
      ", ".join(f"{t} {geo(star[t]):.3f}" for t in TASKS))
tot = sum(share.values())
print("top-K sigma shares: " + ", ".join(f"{s:g} {share[s] / tot * 100:.1f}%" for s in sorted(share)))
print("% regret grid (rows = models, columns = tasks)")
for model, label in MODELS:
    row = [f"{regret[(model, t)]:.1f}" if (model, t) in regret else "--" for t in TASKS]
    print(f"{label} & " + " & ".join(row) + r" \\")
