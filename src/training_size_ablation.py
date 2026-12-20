"""training_size_ablation.py - how many timed training queries does the advisor need?

Offline replay. For each training size n, train the cost model on n randomly chosen queries of
one repetition, test on every cell of the other repetition, then swap. 20 random draws per size.
Usage (from the project root): python src/training_size_ablation.py
"""
import csv
import os

import numpy as np

from advisor import (GRID_DIR, QUERY_DIR, DATASET, load_queries, est_sel, make_features)
from baseline_check import evaluate, fastest_plan, load_repetitions

OUT_CSV = "results/training_size_ablation.csv"
TRAIN_SIZES = [25, 50, 100, 200, 500, 1000, 2500]
SAMPLE_SIZE = 1000
DEGREE = 2
SEEDS = range(20)
SECONDS_PER_TIMED_QUERY = 3.9   # estimate: 2 h 43 min / 2,500 queries in the baseline run


def main():
    reps = load_repetitions(GRID_DIR)
    g = reps[0][1].shape[0]
    queries = [load_queries(os.path.join(QUERY_DIR, "query_" + r[0] + ".txt"), g) for r in reps]
    data = np.loadtxt(DATASET, delimiter=",")

    rows = []
    for n in TRAIN_SIZES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            sample = data[rng.choice(len(data), size=SAMPLE_SIZE, replace=False)]
            a_sorted, b_sorted = np.sort(sample[:, 0]), np.sort(sample[:, 1])
            feats = []
            for q in queries:
                sa = est_sel(a_sorted, q[..., 0], q[..., 1])
                sb = est_sel(b_sorted, q[..., 2], q[..., 3])
                feats.append(make_features(sa, sb, DEGREE))
            for fold in (0, 1):
                x_all = feats[fold].reshape(-1, feats[fold].shape[-1])
                t_all = reps[fold][1].reshape(-1, 4)
                pick = rng.choice(len(x_all), size=n, replace=False)
                weights = []
                for p in range(4):
                    ok = ~np.isnan(t_all[pick, p])
                    weights.append(np.linalg.lstsq(x_all[pick][ok], t_all[pick][ok, p], rcond=None)[0])
                weights = np.array(weights)
                test_t = reps[1 - fold][1]
                chosen = np.argmin(feats[1 - fold] @ weights.T, axis=2) + 1
                acc, imp = evaluate(test_t, chosen)
                rows.append({"train_queries": n, "seed": seed, "fold": fold, "accuracy": acc,
                             "impact": imp, "collscan_chosen": int((chosen == 4).sum())})

    default = []
    for fold in (0, 1):
        default.append(evaluate(reps[1 - fold][1], reps[1 - fold][2]))
    d_acc = np.mean([d[0] for d in default])
    d_imp = np.mean([d[1] for d in default])

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("{:>14}{:>20}{:>20}{:>10}{:>16}".format("train queries", "accuracy %", "impact factor", "coll", "est. timing"))
    for n in TRAIN_SIZES:
        rs = [r for r in rows if r["train_queries"] == n]
        acc = np.array([r["accuracy"] for r in rs])
        imp = np.array([r["impact"] for r in rs])
        coll = np.mean([r["collscan_chosen"] for r in rs])
        minutes = n * SECONDS_PER_TIMED_QUERY / 60
        print("{:>14}{:>12.2f} ±{:>5.2f}{:>12.4f} ±{:>6.4f}{:>10.1f}{:>11.0f} min".format(
            n, acc.mean(), acc.std(), imp.mean(), imp.std(), coll, minutes))
    print("{:>14}{:>12.2f}{:>20.4f}".format("MongoDB default", d_acc, d_imp))
    print("Saved: " + OUT_CSV)


if __name__ == "__main__":
    main()