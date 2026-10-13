
"""Aggregate cost outputs: cost_*.json -> comparison table (markdown).

  python3 ablation/adaptation_and_inference_cost/summarize_exp2.py --root results/ablation/2_cost \
      --out ablation/adaptation_and_inference_cost/cost_table.md
"""

import argparse
import glob
import json
import os

import numpy as np

GIB = 2 ** 30


def ms(x):
    return f"{x * 1e3:.1f} ms"


def fmt_time(sec):
    if sec is None:
        return "—"
    if sec < 1:
        return f"{sec * 1e3:.0f} ms"
    if sec < 3600:
        return f"{sec:.1f} s"
    return f"{sec / 3600:.2f} h"


def agg(vals):
    """mean±std string (a single value if there is only one)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals)) if len(vals) > 1 else 0.0)


def load(root):
    runs = {"tl": [], "fw": [], "grpo": []}
    for path in sorted(glob.glob(os.path.join(root, "**", "cost_*.json"), recursive=True)):
        # Auxiliary outputs (_tune, _selftest, _preflight, ...) are not main runs, so they are excluded.
        # Listing names one by one would let a new auxiliary directory silently mix into the averages
        # (_preflight did exactly that and contaminated the first table), so the '_' prefix rule is used.
        rel = os.path.relpath(path, root)
        if any(part.startswith("_") for part in rel.split(os.sep)[:-1]):
            continue
        with open(path) as f:
            d = json.load(f)
        base = os.path.basename(path)
        if base.startswith("cost_grpo"):
            runs["grpo"].append((path, d))
        elif "meta" in d:
            runs[d["meta"]["method"]].append((path, d))
    return runs


def randopt_row(name, entries, extrapolate_to):
    """Builds the rows shared by tl/fw."""
    dims, svd, init_wc, step, search_extra, peak, ens_per_model, ens_total = ([] for _ in range(8))
    n_fit = pop = None
    for _, d in entries:
        p = d.get("params", {})
        if name.startswith("Subspace"):
            dims.append(d.get("init", {}).get("v_dim"))
        else:
            dims.append(p.get("total_params"))
        svd.append(d.get("svd_breakdown", {}).get("svd_total_sec"))
        init_wc.append(d.get("init", {}).get("init_wall_clock_sec"))
        s = d.get("search", {})
        step.append(s.get("sec_per_step"))
        if s.get("sec_per_step") is not None:
            search_extra.append(s["sec_per_step"] * extrapolate_to)
        n_fit = s.get("n_fit", n_fit)
        pop = s.get("population_size", pop)
        m = d.get("mem_after_search") or d.get("mem_after_perturb") or {}
        if m.get("max_allocated_bytes"):
            peak.append(m["max_allocated_bytes"] / GIB)
        e = d.get("ensemble")
        if e:
            ens_per_model.append(e.get("sec_per_model"))
            ens_total.append(e.get("wall_clock_sec"))

    dim_m, _ = agg(dims)
    svd_m, svd_s = agg(svd)
    init_m, _ = agg(init_wc)
    step_m, step_s = agg(step)
    tot_m, _ = agg(search_extra)
    peak_m, _ = agg(peak)
    epm_m, _ = agg(ens_per_model)

    return {
        "method": name,
        "n_seeds": len(entries),
        "search_dim": int(dim_m) if dim_m else None,
        "svd_sec": svd_m,
        "init_sec": init_m,
        "step_sec": step_m,
        "step_std": step_s,
        "total_search_sec": tot_m,
        "peak_gib": peak_m,
        "ens_per_model_sec": epm_m,
        "n_fit": n_fit,
        "measured_pop": pop,
    }


def grpo_row(entries):
    dims, train_t, peak, per_sample, epochs = [], [], [], [], []
    for _, d in entries:
        g = d.get("grpo", {}) or {}
        dims.append(g.get("v_dim"))
        train_t.append(g.get("train_time_sec"))
        per_sample.append(g.get("sec_per_train_sample_epoch"))
        epochs.append(g.get("num_epochs"))
        m = d.get("mem", {})
        if m.get("max_allocated_bytes"):
            peak.append(m["max_allocated_bytes"] / GIB)
    dim_m, _ = agg(dims)
    tt_m, _ = agg(train_t)
    ps_m, _ = agg(per_sample)
    peak_m, _ = agg(peak)
    ep_m, _ = agg(epochs)
    return {
        "method": "TinyLoRA + GRPO",
        "n_seeds": len(entries),
        "search_dim": int(dim_m) if dim_m else None,
        "svd_sec": None,
        "init_sec": None,
        "step_sec": ps_m,
        "step_std": 0.0,
        "total_search_sec": tt_m,
        "peak_gib": peak_m,
        "ens_per_model_sec": None,
        "n_fit": None,
        "measured_pop": None,
        "epochs": ep_m,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/ablation/2_cost")
    ap.add_argument("--out", default="ablation/adaptation_and_inference_cost/cost_table.md")
    ap.add_argument("--extrapolate_to", type=int, default=1000,
                    help="Population N to extrapolate the total search time to")
    a = ap.parse_args()

    runs = load(a.root)
    rows = []
    if runs["tl"]:
        rows.append(randopt_row("Subspace (TL-RandOpt)", runs["tl"], a.extrapolate_to))
    if runs["fw"]:
        rows.append(randopt_row("Full-Weight RandOpt", runs["fw"], a.extrapolate_to))
    if runs["grpo"]:
        rows.append(grpo_row(runs["grpo"]))

    if not rows:
        print(f"No cost_*.json found under {a.root}")
        return

    lines = []
    lines.append(f"| Method | Search dim | One-time SVD init | wall-clock per step | "
                 f"Total search (N={a.extrapolate_to}) | peak GPU mem | Ensemble inference (per model) | seeds |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        dim = f"{r['search_dim']:,}" if r["search_dim"] else "—"
        svd = fmt_time(r["svd_sec"]) if r["svd_sec"] else "—"
        step = (f"{r['step_sec']:.2f} s ± {r['step_std']:.2f}"
                if r["step_sec"] else "—")
        tot = fmt_time(r["total_search_sec"])
        peak = f"{r['peak_gib']:.2f} GiB" if r["peak_gib"] else "—"
        ens = fmt_time(r["ens_per_model_sec"]) if r["ens_per_model_sec"] else "—"
        lines.append(f"| {r['method']} | {dim} | {svd} | {step} | {tot} | {peak} | {ens} | "
                     f"{r['n_seeds']} |")

    table = "\n".join(lines)
    print(table)
    print()
    for r in rows:
        print(f"# {r['method']}: measured_pop={r.get('measured_pop')} n_fit={r.get('n_fit')}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("<!-- ablation/adaptation_and_inference_cost/summarize_exp2.py auto-generated -->\n\n")
        f.write(table + "\n\n")
        f.write("Measurement details\n\n")
        for r in rows:
            f.write(f"- **{r['method']}**: seeds={r['n_seeds']}, "
                    f"measured population={r.get('measured_pop')}, n_fit={r.get('n_fit')}\n")
    print(f"\nSaved: {a.out}")

    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
