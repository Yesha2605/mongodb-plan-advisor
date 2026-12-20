"""live_validation.py - run default / advisor / oracle plans on the live MongoDB.

Our own implementation. The advisor is trained on repetition 1's timings and used on
queries from repetition 2. Latency is wall-clock time on the client and includes the
advisor's own planning time.
Usage (from the project root): python src/live_validation.py [n_queries] [repeats]
"""
import csv
import os
import random
import sys
import time

import numpy as np
from pymongo import MongoClient

from advisor import load_queries, est_sel, make_features, fit_cost_model
from baseline_check import fastest_plan, load_repetitions

GRID_DIR = "data/uniform_g50_grids"
QUERY_DIR = "data/uniform_g50_queries"
DATASET = "data/uniform_g50_dataset/uniform_dist.txt"
OUT_CSV = "results/live_validation.csv"
SAMPLE_SIZE = 1000
DEGREE = 2
SEED = 0
PROJECTION = {"_id": 0, "a": 1, "b": 1}
HINTS = {1: "aIdx", 2: "bIdx", 3: "coverIdx", 4: [("$natural", 1)]}
METHODS = ["default", "advisor", "oracle"]


def run_query(coll, query, plan):
    """Execute one query (optionally hinted) and return (latency in ms, number of documents)."""
    t0 = time.perf_counter()
    cursor = coll.find(query, PROJECTION)
    if plan is not None:
        cursor = cursor.hint(HINTS[plan])
    n = len(list(cursor))
    return (time.perf_counter() - t0) * 1000, n


def advise_one(q, a_sorted, b_sorted, weights):
    """Advisor for a single query: estimate selectivities from the sample, pick cheapest plan."""
    sa = np.array(est_sel(a_sorted, q[0], q[1]))
    sb = np.array(est_sel(b_sorted, q[2], q[3]))
    x = make_features(sa, sb, DEGREE)
    return int(np.argmin(x @ weights.T)) + 1


def main(n_queries, repeats):
    reps = load_repetitions(GRID_DIR)
    granularity = reps[0][1].shape[0]
    q_train = load_queries(os.path.join(QUERY_DIR, "query_" + reps[0][0] + ".txt"), granularity)
    q_test = load_queries(os.path.join(QUERY_DIR, "query_" + reps[1][0] + ".txt"), granularity)

    data = np.loadtxt(DATASET, delimiter=",")
    rng = np.random.default_rng(SEED)
    sample = data[rng.choice(len(data), size=SAMPLE_SIZE, replace=False)]
    a_sorted, b_sorted = np.sort(sample[:, 0]), np.sort(sample[:, 1])

    sa = est_sel(a_sorted, q_train[..., 0], q_train[..., 1])
    sb = est_sel(b_sorted, q_train[..., 2], q_train[..., 3])
    weights = fit_cost_model(make_features(sa, sb, DEGREE), reps[0][1])
    oracle = fastest_plan(reps[1][1])

    cells = random.Random(SEED).sample(range(granularity ** 2), n_queries)
    test_queries = []
    for idx in cells:
        r, c = divmod(idx, granularity)
        q = q_test[r, c]
        query = {"a": {"$gte": int(q[0]), "$lt": int(q[1])}, "b": {"$gte": int(q[2]), "$lt": int(q[3])}}
        test_queries.append((q, query, int(oracle[r, c])))

    coll = MongoClient("mongodb://localhost/")["experiment0"]["uniform"]
    print("Training on repetition 1, testing on {} queries from repetition 2, {} repeats".format(n_queries, repeats))
    print("Warming up ...")
    for _, query, _ in test_queries[:20]:
        run_query(coll, query, None)

    rows = []
    mismatches = 0
    for rep in range(repeats):
        order_rng = random.Random(rep)
        for qi, (q, query, oracle_plan) in enumerate(test_queries):
            methods = METHODS[:]
            order_rng.shuffle(methods)
            counts = set()
            for m in methods:
                plan_ms, plan = 0.0, None
                if m == "advisor":
                    t0 = time.perf_counter()
                    plan = advise_one(q, a_sorted, b_sorted, weights)
                    plan_ms = (time.perf_counter() - t0) * 1000
                elif m == "oracle":
                    plan = oracle_plan
                exec_ms, n = run_query(coll, query, plan)
                counts.add(n)
                rows.append({"repeat": rep, "query": qi, "method": m, "plan": plan if plan else 0,
                             "plan_ms": plan_ms, "exec_ms": exec_ms, "total_ms": plan_ms + exec_ms})
            if len(counts) > 1:
                mismatches += 1
        print("  repeat {}/{} done".format(rep + 1, repeats))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("")
    print("{:<10}{:>16}{:>16}{:>18}{:>16}".format("method", "mean ms", "p95 ms", "throughput q/s", "exec-only ms"))
    for m in METHODS:
        mean_l, p95_l, thr, ex = [], [], [], []
        for rep in range(repeats):
            rs = [r for r in rows if r["method"] == m and r["repeat"] == rep]
            tot = np.array([r["total_ms"] for r in rs])
            mean_l.append(tot.mean())
            p95_l.append(np.percentile(tot, 95))
            thr.append(len(tot) / (tot.sum() / 1000))
            ex.append(np.mean([r["exec_ms"] for r in rs]))
        print("{:<10}{:>9.1f} ±{:>5.1f}{:>9.1f} ±{:>5.1f}{:>11.2f} ±{:>5.2f}{:>16.1f}".format(
            m, np.mean(mean_l), np.std(mean_l), np.mean(p95_l), np.std(p95_l),
            np.mean(thr), np.std(thr), np.mean(ex)))

    adv = [r for r in rows if r["method"] == "advisor" and r["repeat"] == 0]
    orc = [r for r in rows if r["method"] == "oracle" and r["repeat"] == 0]
    agree = sum(1 for a, o in zip(adv, orc) if a["plan"] == o["plan"])
    print("")
    print("Advisor picked the oracle plan for {} of {} queries".format(agree, n_queries))
    print("Advisor plan counts (1=A, 2=B, 3=Cover, 4=Coll): " +
          str({p: sum(1 for a in adv if a["plan"] == p) for p in (1, 2, 3, 4)}))
    print("Advisor planning time per query: {:.3f} ms (mean)".format(np.mean([r["plan_ms"] for r in adv])))
    print("Queries where methods returned different document counts: {}".format(mismatches))
    print("Saved: " + OUT_CSV)


if __name__ == "__main__":
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    n_r = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    main(n_q, n_r)