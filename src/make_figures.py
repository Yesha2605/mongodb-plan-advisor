"""make_figures.py - draw the report figures from the saved result files.

No experiment is re-run: every figure is drawn from files in results/ (and the baseline grids for
the plan maps). Usage (from the project root): python src/make_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from advisor import GRID_DIR, QUERY_DIR, DATASET, est_sel, fit_cost_model, load_queries, make_features
from baseline_check import fastest_plan, load_repetitions

RES = "results"
OUT = os.path.join(RES, "figures")
SAMPLE_SIZE, DEGREE, SEED = 1000, 2, 0
C_DEFAULT, C_ADVISOR, C_ORACLE, C_OTHER = "#c0504d", "#1f77b4", "#4f9a4f", "#8c8c8c"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})


def yerr(mean, std, col):
    """Error bars. The impact factor cannot be below 1, so its lower bar is clipped at 1."""
    mean, std = np.asarray(mean, dtype=float), np.asarray(std, dtype=float)
    lower = np.minimum(std, mean - 1.0) if col == "impact" else std
    return np.vstack([np.maximum(lower, 0), std])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved " + path)


def fig_main():
    df = pd.read_csv(os.path.join(RES, "advisor_results.csv"), dtype={"sample_size": str, "degree": str})
    adv = df[(df.method == "Advisor (sample + cost model)") & (df.sample_size == "1000") & (df.degree == "2")]
    rows = [("MongoDB\ndefault", df[df.method == "MongoDB default"], C_DEFAULT),
            ("Always\ncover index", df[df.method == "Always cover index"], C_OTHER),
            ("Cell lookup\n(exact bins)", df[df.method == "Cell lookup (exact bins)"], C_OTHER),
            ("Advisor\n(1000 docs,\nquadratic)", adv, C_ADVISOR),
            ("Oracle", df[df.method == "Oracle (best in hindsight)"], C_ORACLE)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, col, label in ((axes[0], "accuracy", "Accuracy (%)"), (axes[1], "impact", "Impact factor (1 = best)")):
        vals = [r[1][col].mean() for r in rows]
        errs = [r[1][col].std(ddof=0) for r in rows]
        ax.bar(range(len(rows)), vals, yerr=yerr(vals, errs, col), color=[r[2] for r in rows], capsize=3)
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.text(i, v + e, "{:.1f}".format(v) if col == "accuracy" else "{:.3f}".format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], fontsize=8)
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 112)
    axes[1].set_ylim(1.0, 3.15)
    save(fig, "fig1_main_comparison.png")


def fig_sample_model():
    df = pd.read_csv(os.path.join(RES, "advisor_results.csv"), dtype={"sample_size": str, "degree": str})
    adv = df[df.method == "Advisor (sample + cost model)"].copy()
    adv["sample_size"] = adv.sample_size.astype(int)
    default = df[df.method == "MongoDB default"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, label in ((axes[0], "accuracy", "Accuracy (%)"), (axes[1], "impact", "Impact factor")):
        for degree, name, color in (("1", "linear cost model", C_OTHER), ("2", "quadratic cost model", C_ADVISOR)):
            g = adv[adv.degree == degree].groupby("sample_size")[col]
            ax.errorbar(g.mean().index, g.mean().values, yerr=yerr(g.mean().values, g.std(ddof=0).values, col),
                        marker="o", capsize=3, label=name, color=color)
        ax.axhline(default[col].mean(), color=C_DEFAULT, linestyle="--", label="MongoDB default")
        ax.set_xscale("log")
        ax.set_xlabel("Documents in the selectivity sample")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Impact factor (1 = best)")
    save(fig, "fig2_sample_size_and_model.png")


def fig_training():
    df = pd.read_csv(os.path.join(RES, "training_size_ablation.csv"))
    default = pd.read_csv(os.path.join(RES, "advisor_results.csv"), dtype={"sample_size": str, "degree": str})
    default = default[default.method == "MongoDB default"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, label in ((axes[0], "accuracy", "Accuracy (%)"), (axes[1], "impact", "Impact factor")):
        g = df.groupby("train_queries")[col]
        ax.errorbar(g.mean().index, g.mean().values, yerr=yerr(g.mean().values, g.std(ddof=0).values, col),
                    marker="o", capsize=3, color=C_ADVISOR, label="Advisor")
        ax.axhline(default[col].mean(), color=C_DEFAULT, linestyle="--", label="MongoDB default")
        ax.set_xscale("log")
        ax.set_xlabel("Timed training queries")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Impact factor (1 = best)")
    save(fig, "fig3_training_size.png")


def fig_live():
    df = pd.read_csv(os.path.join(RES, "overhead_check.csv"))
    order = [("default", "MongoDB\ndefault"), ("default_forced", "MongoDB plan,\nforced with hint"),
             ("advisor", "Advisor"), ("oracle", "Oracle")]
    colors = [C_DEFAULT, C_OTHER, C_ADVISOR, C_ORACLE]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, stat, label in ((axes[0], "mean", "Mean latency (ms)"), (axes[1], "p95", "p95 latency (ms)")):
        vals, errs = [], []
        for m, _ in order:
            per_rep = [df[(df.method == m) & (df.repeat == r)].total_ms for r in sorted(df.repeat.unique())]
            v = [x.mean() if stat == "mean" else np.percentile(x, 95) for x in per_rep]
            vals.append(np.mean(v))
            errs.append(np.std(v))
        ax.bar(range(len(order)), vals, yerr=errs, color=colors, capsize=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o[1] for o in order], fontsize=8)
        ax.set_ylabel(label)
    save(fig, "fig4_live_latency.png")


def fig_robust():
    df = pd.read_csv(os.path.join(RES, "robustness.csv"))
    datasets = list(dict.fromkeys(df.dataset))
    series = [("MongoDB default", "MongoDB default", C_DEFAULT),
              ("advisor (trained on uniform_100k)", "Advisor, trained on uniform_100k only", "#7fb2d9"),
              ("advisor (trained on own data)", "Advisor, trained on own data", C_ADVISOR)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    width = 0.26
    for ax, col, label in ((axes[0], "accuracy", "Accuracy (%)"), (axes[1], "impact", "Impact factor")):
        for i, (key, name, color) in enumerate(series):
            vals, errs = [], []
            for d in datasets:
                r = df[(df.dataset == d) & (df.method == key)]
                vals.append(r[col].iloc[0] if len(r) else np.nan)
                errs.append(r[col + "_std"].iloc[0] if len(r) else 0)
            ax.bar(np.arange(len(datasets)) + (i - 1) * width, vals, width, yerr=yerr(vals, errs, col),
                   color=color, capsize=2)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets, rotation=20, fontsize=8)
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(bottom=1.0)
    axes[1].set_ylabel("Impact factor (1 = best)")
    handles = [mpatches.Patch(color=c, label=n) for _, n, c in series]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fig5_robustness.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved " + path)


def fig_maps():
    reps = load_repetitions(GRID_DIR)
    g = reps[0][1].shape[0]
    queries = [load_queries(os.path.join(QUERY_DIR, "query_" + r[0] + ".txt"), g) for r in reps]
    data = np.loadtxt(DATASET, delimiter=",")
    idx = np.random.default_rng(SEED).choice(len(data), size=SAMPLE_SIZE, replace=False)
    a_s, b_s = np.sort(data[idx, 0]), np.sort(data[idx, 1])
    feats = [make_features(est_sel(a_s, q[..., 0], q[..., 1]), est_sel(b_s, q[..., 2], q[..., 3]), DEGREE)
             for q in queries]
    weights = fit_cost_model(feats[0], reps[0][1])  # trained on repetition 1 only
    advisor = np.argmin(feats[1] @ weights.T, axis=2) + 1  # applied to repetition 2
    maps = [("MongoDB default", reps[1][2]), ("Advisor", advisor), ("Fastest plan (oracle)", fastest_plan(reps[1][1]))]
    cmap = ListedColormap(["orange", "green", "blue", "yellow"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, (title, grid) in zip(axes, maps):
        ax.pcolormesh(grid, cmap=cmap, vmin=0.5, vmax=4.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Selectivity of range on A")
        ax.set_xticks([0, g / 2, g])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(False)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Selectivity of range on B")
    axes[0].set_yticks([0, g / 2, g])
    axes[0].set_yticklabels(["0", "0.5", "1"])
    handles = [mpatches.Patch(color=c, label=l) for c, l in
               (("orange", "index A"), ("green", "index B"), ("blue", "covering index"), ("yellow", "collection scan"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fig6_plan_maps.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved " + path)


if __name__ == "__main__":
    fig_main()
    fig_sample_model()
    fig_training()
    fig_live()
    fig_robust()
    fig_maps()