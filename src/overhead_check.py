"""overhead_check.py - separate 'worse plan choice' from 'plan-selection overhead'.

Four methods on the live MongoDB, same queries, order shuffled per query:
  default          : no hint, MongoDB picks the plan itself
  default_forced   : the plan MongoDB's own planner reports (via explain), forced with hint()
  advisor          : our advisor's plan, forced with hint()
  oracle           : best plan in hindsight, forced with hint()
Usage (from the project root): python src/overhead_check.py [n_queries] [repeats]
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
from live_validation import (GRID_DIR, QUERY_DIR, DATASET, SAMPLE_SIZE, DEGREE, SEED,
                             PROJECTION, run_query, advise_one)

OUT_CSV = "results/overhead_check.csv"
METHODS = ["default", "default_forced", "advisor", "oracle"]


def mongo_plan(coll, query):
    """Plan code MongoDB's planner reports for this query (same rule as the base paper)."""
    winning = str(coll.find(query, PROJECTION).explain()["queryPlanner"]["winningPlan"])
    for text, code in (("aIdx", 1), ("bIdx", 2), ("coverIdx", 3), ("COLLSCAN", 4)):
        if text in winning:
            return code
    return 0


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

    coll = MongoClient("mongodb://localhost/")["experiment0"]["uniform"]
    cells = random.Random(SEED).sample(range(granularity ** 2), n_queries)
    test_queries = []
    print("Asking MongoDB's planner for its plan on {} queries ...".format(n_queries))
    for idx in cells:
        r, c = divmod(idx, granularity)
        q = q_test[r, c]
        query = {"a": {"$gte": int(q[0]), "$lt": int(q[1])}, "b": {"$gte": int(q[2]), "$lt": int(q[3])}}
        test_queries.append((q, query, int(oracle[r, c]), mongo_plan(coll, query)))

    print("Warming up ...")
    for _, query, _, _ in test_queries[:20]:
        run_query(coll, query, None)

    rows = []
    for rep in range(repeats):
        order_rng = random.Random(rep)
        for qi, (q, query, oracle_plan, default_plan) in enumerate(test_queries):
            methods = METHODS[:]
            order_rng.shuffle(methods)
            for m in methods:
                plan_ms, plan = 0.0, None
                if m == "default_forced":
                    plan = default_plan
                elif m == "advisor":
                    t0 = time.perf_counter()
                    plan = advise_one(q, a_sorted, b_sorted, weights)
                    plan_ms = (time.perf_counter() - t0) * 1000
                elif m == "oracle":
                    plan = oracle_plan
                exec_ms, _ = run_query(coll, query, plan)
                rows.append({"repeat": rep, "query": qi, "method": m, "plan": plan if plan else 0,
                             "total_ms": plan_ms + exec_ms})
        print("  repeat {}/{} done".format(rep + 1, repeats))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("")
    print("{:<16}{:>16}{:>16}".format("method", "mean ms", "p95 ms"))
    for m in METHODS:
        means, p95s = [], []
        for rep in range(repeats):
            tot = np.array([r["total_ms"] for r in rows if r["method"] == m and r["repeat"] == rep])
            means.append(tot.mean())
            p95s.append(np.percentile(tot, 95))
        print("{:<16}{:>9.1f} ±{:>5.1f}{:>9.1f} ±{:>5.1f}".format(
            m, np.mean(means), np.std(means), np.mean(p95s), np.std(p95s)))

    n = len(test_queries)
    agree_default = sum(1 for t in test_queries if t[3] == t[2])
    print("")
    print("MongoDB's own planner picked the oracle plan for {} of {} queries".format(agree_default, n))
    print("MongoDB planner plan counts (1=A, 2=B, 3=Cover, 4=Coll): " +
          str({p: sum(1 for t in test_queries if t[3] == p) for p in (1, 2, 3, 4)}))
    print("Saved: " + OUT_CSV)


if __name__ == "__main__":
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    n_r = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    main(n_q, n_r)