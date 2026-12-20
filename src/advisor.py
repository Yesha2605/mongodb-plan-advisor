"""advisor.py - sample-based selectivity estimation + per-plan cost model.

Our own implementation (no code from the base repository).
Train on one repetition's timings, test on the other, then swap.
Usage (from the project root): python src/advisor.py
"""
import csv
import glob
import os

import numpy as np

from baseline_check import evaluate, fastest_plan, load_repetitions

GRID_DIR = "data/uniform_g50_grids"
QUERY_DIR = "data/uniform_g50_queries"
DATASET = "data/uniform_g50_dataset/uniform_dist.txt"
OUT_CSV = "results/advisor_results.csv"
SAMPLE_SIZES = [100, 500, 1000, 5000, 20000]
DEGREES = [1, 2]
SEEDS = range(10)


def load_queries(path, granularity):
    """Return array (G, G, 4): a_lo, a_hi, b_lo, b_hi of the query in each grid cell."""
    q = np.zeros((granularity, granularity, 4))
    with open(path) as f:
        for line in f:
            if line.strip():
                a_lo, a_hi, b_lo, b_hi, b_i, a_i = [int(x) for x in line.split(",")]
                q[b_i, a_i] = (a_lo, a_hi, b_lo, b_hi)
    return q


def est_sel(sorted_vals, lo, hi):
    """Estimated selectivity of the range [lo, hi) from a sorted sample."""
    n = len(sorted_vals)
    hi_pos = np.searchsorted(sorted_vals, hi, side="left")
    lo_pos = np.searchsorted(sorted_vals, lo, side="left")
    return (hi_pos - lo_pos) / n


def make_features(sa, sb, degree):
    cols = [np.ones_like(sa), sa, sb]
    if degree >= 2:
        cols += [sa * sb, sa ** 2, sb ** 2]
    return np.stack(cols, axis=-1)


def fit_cost_model(X, times):
    """One least-squares model per plan. Returns weights of shape (4, features)."""
    xf = X.reshape(-1, X.shape[-1])
    tf = times.reshape(-1, 4)
    weights = []
    for p in range(4):
        ok = ~np.isnan(tf[:, p])
        w = np.linalg.lstsq(xf[ok], tf[ok, p], rcond=None)[0]
        weights.append(w)
    return np.array(weights)


def advise(X, weights):
    """Pick the plan with the lowest predicted time in every cell (codes 1..4)."""
    return np.argmin(X @ weights.T, axis=2) + 1


def main():
    reps = load_repetitions(GRID_DIR)
    granularity = reps[0][1].shape[0]
    queries = []
    for rep_id, _, _ in reps:
        queries.append(load_queries(os.path.join(QUERY_DIR, "query_" + rep_id + ".txt"), granularity))
    data = np.loadtxt(DATASET, delimiter=",")
    print("Loaded {} documents, {} repetitions, grid {}x{}".format(len(data), len(reps), granularity, granularity))

    rows = []

    def add(method, sample, degree, seed, fold, chosen, times):
        acc, imp = evaluate(times, chosen)
        rows.append({"method": method, "sample_size": sample, "degree": degree, "seed": seed,
                     "fold": fold, "accuracy": acc, "impact": imp,
                     "collscan_chosen": int((chosen == 4).sum())})

    for fold in (0, 1):
        _, train_t, _ = reps[fold]
        _, test_t, test_plan = reps[1 - fold]
        add("MongoDB default", "-", "-", "-", fold, test_plan, test_t)
        add("Oracle (best in hindsight)", "-", "-", "-", fold, fastest_plan(test_t), test_t)
        add("Always cover index", "-", "-", "-", fold, np.full(test_plan.shape, 3), test_t)
        add("Cell lookup (exact bins)", "-", "-", "-", fold, fastest_plan(train_t), test_t)

    for n in SAMPLE_SIZES:
        for degree in DEGREES:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                sample = data[rng.choice(len(data), size=n, replace=False)]
                a_sorted, b_sorted = np.sort(sample[:, 0]), np.sort(sample[:, 1])
                feats = []
                for q in queries:
                    sa = est_sel(a_sorted, q[..., 0], q[..., 1])
                    sb = est_sel(b_sorted, q[..., 2], q[..., 3])
                    feats.append(make_features(sa, sb, degree))
                for fold in (0, 1):
                    weights = fit_cost_model(feats[fold], reps[fold][1])
                    chosen = advise(feats[1 - fold], weights)
                    add("Advisor (sample + cost model)", n, degree, seed, fold, chosen, reps[1 - fold][1])

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["method"], str(r["sample_size"]), str(r["degree"])), []).append(r)
    print("{:<31}{:>7}{:>5}{:>16}{:>18}{:>10}".format("method", "sample", "deg", "accuracy %", "impact factor", "coll"))
    for (method, n, deg), rs in groups.items():
        acc = np.array([r["accuracy"] for r in rs])
        imp = np.array([r["impact"] for r in rs])
        coll = np.mean([r["collscan_chosen"] for r in rs])
        print("{:<31}{:>7}{:>5}{:>9.2f} ±{:>5.2f}{:>10.4f} ±{:>6.4f}{:>8.1f}".format(
            method, n, deg, acc.mean(), acc.std(), imp.mean(), imp.std(), coll))
    print("Saved: " + OUT_CSV)


if __name__ == "__main__":
    main()