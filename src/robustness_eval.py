"""robustness_eval.py - does the advisor still work on other data shapes and a larger dataset?

Offline replay on the timings produced by robust_time.py (200 queries per dataset).
  default           : the plan MongoDB's own planner chose
  oracle            : the fastest plan in hindsight
  advisor (uniform) : cost model trained on uniform_100k repetition 0 only (100 timed queries);
                      selectivity is estimated from a 1000-document sample of the TARGET dataset
  advisor (own)     : cost model trained on the target dataset's other repetition (100 queries)
Usage (from the project root): python src/robustness_eval.py
"""
import csv
import os

import numpy as np

from advisor import est_sel, fit_cost_model, make_features
from robust_build import CONFIGS, QUERY_DIR, REPS, make_dataset

OUT_CSV = "results/robustness.csv"
SAMPLE_SIZE = 1000
DEGREE = 2
SEEDS = range(10)
TARGETS = ["uniform_100k", "linear_100k", "normal_100k", "zipf_100k", "uniform_500k"]
TRAIN_SOURCE = "uniform_100k"


def load_rep(name, rep):
    with open(os.path.join(QUERY_DIR, "queries_{}_rep{}.csv".format(name, rep))) as f:
        q = np.array([[float(r["a_lo"]), float(r["a_hi"]), float(r["b_lo"]), float(r["b_hi"])]
                      for r in csv.DictReader(f)])
    with open(os.path.join(QUERY_DIR, "times_{}_rep{}.csv".format(name, rep))) as f:
        rows = list(csv.DictReader(f))
    times = np.array([[float(r["t_a"]), float(r["t_b"]), float(r["t_cover"]), float(r["t_coll"])]
                      for r in rows])
    mongo = np.array([int(r["mongo_plan"]) for r in rows])
    return q, times, mongo


_cache = {}


def dataset(name):
    if name not in _cache:
        dist, n, seed = CONFIGS[name]
        _cache[name] = make_dataset(dist, n, seed)
    return _cache[name]


def sorted_sample(name, seed):
    a, b = dataset(name)
    idx = np.random.default_rng(seed).choice(len(a), size=SAMPLE_SIZE, replace=False)
    return np.sort(a[idx]), np.sort(b[idx])


def features(q, a_sorted, b_sorted):
    return make_features(est_sel(a_sorted, q[:, 0], q[:, 1]), est_sel(b_sorted, q[:, 2], q[:, 3]), DEGREE)


def predict(x, weights):
    return np.argmin(x @ weights.T, axis=1) + 1


def score(times, chosen):
    """accuracy %, mean impact factor, mean server ms of the chosen plans, collection scans chosen."""
    best = np.argmin(times, axis=1) + 1  # ties go to the lower plan code
    idx = np.arange(len(times))
    t_chosen, t_best = times[idx, chosen - 1], times[idx, best - 1]
    factor = np.where(t_best == 0, 1.0, t_chosen / np.where(t_best == 0, 1.0, t_best))
    return (100.0 * float((chosen == best).mean()), float(factor.mean()),
            float(t_chosen.mean()), int((chosen == 4).sum()))


def main():
    data = {(n, r): load_rep(n, r) for n in TARGETS for r in range(REPS)}
    q_train, t_train, _ = data[(TRAIN_SOURCE, 0)]
    results = []

    for target in TARGETS:
        q_all = np.concatenate([data[(target, r)][0] for r in range(REPS)])
        t_all = np.concatenate([data[(target, r)][1] for r in range(REPS)])
        m_all = np.concatenate([data[(target, r)][2] for r in range(REPS)])
        if (m_all == 0).any():
            print("WARNING: {} queries on {} had no recognised MongoDB plan".format(int((m_all == 0).sum()), target))
            m_all = np.where(m_all == 0, 1, m_all)
        results.append((target, "MongoDB default", score(t_all, m_all), None))
        results.append((target, "Oracle (best in hindsight)", score(t_all, np.argmin(t_all, axis=1) + 1), None))

        per_seed = {"advisor (trained on uniform_100k)": [], "advisor (trained on own data)": []}
        for seed in SEEDS:
            ts = sorted_sample(target, seed)
            if target != TRAIN_SOURCE:
                tr = sorted_sample(TRAIN_SOURCE, seed)
                w = fit_cost_model(features(q_train, *tr), t_train)
                per_seed["advisor (trained on uniform_100k)"].append(score(t_all, predict(features(q_all, *ts), w)))
            q0, t0, _ = data[(target, 0)]
            q1, t1, _ = data[(target, 1)]
            x0, x1 = features(q0, *ts), features(q1, *ts)
            w0, w1 = fit_cost_model(x0, t0), fit_cost_model(x1, t1)
            chosen = np.concatenate([predict(x0, w1), predict(x1, w0)])  # each repetition predicted by the other
            per_seed["advisor (trained on own data)"].append(score(t_all, chosen))
        for method, vals in per_seed.items():
            if vals:
                results.append((target, method, tuple(np.mean(vals, axis=0)), tuple(np.std(vals, axis=0))))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "accuracy", "accuracy_std", "impact", "impact_std",
                         "server_ms", "server_ms_std", "collscan_chosen"])
        for target, method, mean, std in results:
            s = std if std is not None else (0, 0, 0, 0)
            writer.writerow([target, method, round(mean[0], 2), round(s[0], 2), round(mean[1], 4),
                             round(s[1], 4), round(mean[2], 2), round(s[2], 2), round(mean[3], 1)])

    print("{:<14}{:<36}{:>16}{:>18}{:>13}{:>7}".format("dataset", "method", "accuracy %", "impact factor",
                                                        "server ms", "coll"))
    last = None
    for target, method, mean, std in results:
        if last and target != last:
            print("")
        last = target
        if std is None:
            print("{:<14}{:<36}{:>16.2f}{:>18.4f}{:>13.1f}{:>7.0f}".format(target, method, mean[0], mean[1], mean[2], mean[3]))
        else:
            print("{:<14}{:<36}{:>9.2f} ±{:>4.2f}{:>10.4f} ±{:>6.4f}{:>13.1f}{:>7.1f}".format(
                target, method, mean[0], std[0], mean[1], std[1], mean[2], mean[3]))
    print("Saved: " + OUT_CSV)


if __name__ == "__main__":
    main()