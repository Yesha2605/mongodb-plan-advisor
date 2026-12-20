"""robust_time.py - time every plan for the robustness and scale workloads.

Our own implementation. For each query: run it forced to each of the four plans (index A,
index B, covering index, collection scan), read the server-side execution time from explain(),
and record the plan MongoDB itself picks when no hint is given.
Resumable: a finished (dataset, repetition) file is skipped.
Usage (from the project root): python src/robust_time.py [dataset_name ...]
"""
import csv
import os
import sys
import time

from pymongo import MongoClient

from robust_build import CONFIGS, DB_NAME, QUERY_DIR, REPS

PROJECTION = {"_id": 0, "a": 1, "b": 1}
HINTS = ["aIdx", "bIdx", "coverIdx", [("$natural", 1)]]  # plan codes 1..4
FIELDS = ["b_i", "a_i", "t_a", "t_b", "t_cover", "t_coll", "mongo_plan"]


def time_file(name, rep):
    return os.path.join(QUERY_DIR, "times_{}_rep{}.csv".format(name, rep))


def mongo_plan_code(coll, query):
    winning = str(coll.find(query, PROJECTION).explain()["queryPlanner"]["winningPlan"])
    for text, code in (("aIdx", 1), ("bIdx", 2), ("coverIdx", 3), ("COLLSCAN", 4)):
        if text in winning:
            return code
    return 0


def to_query(r):
    return {"a": {"$gte": int(r["a_lo"]), "$lt": int(r["a_hi"])},
            "b": {"$gte": int(r["b_lo"]), "$lt": int(r["b_hi"])}}


def summary(name):
    rows = []
    for rep in range(REPS):
        with open(time_file(name, rep)) as f:
            rows += list(csv.DictReader(f))
    correct = coll_best = 0
    for r in rows:
        ts = [int(r["t_a"]), int(r["t_b"]), int(r["t_cover"]), int(r["t_coll"])]
        best = ts.index(min(ts)) + 1
        correct += int(r["mongo_plan"]) == best
        coll_best += best == 4
    print("{}: MongoDB picked the fastest plan for {:.1f}% of {} queries; "
          "a collection scan was fastest for {}".format(name, 100.0 * correct / len(rows), len(rows), coll_best))


def main(names):
    client = MongoClient("mongodb://localhost/")
    for name in names:
        coll = client[DB_NAME][name]
        for rep in range(REPS):
            out = time_file(name, rep)
            if os.path.exists(out):
                print("{} rep {}: already done, skipping".format(name, rep))
                continue
            with open(os.path.join(QUERY_DIR, "queries_{}_rep{}.csv".format(name, rep))) as f:
                queries = list(csv.DictReader(f))
            for r in queries[:10]:  # warm-up
                list(coll.find(to_query(r), PROJECTION))
            rows = []
            start = time.time()
            for i, r in enumerate(queries):
                query = to_query(r)
                times = [coll.find(query, PROJECTION).hint(h).explain()["executionStats"]["executionTimeMillis"]
                         for h in HINTS]
                rows.append([r["b_i"], r["a_i"]] + times + [mongo_plan_code(coll, query)])
                if (i + 1) % 20 == 0:
                    print("  {} rep {}: {}/{} queries, {:.1f} min elapsed".format(
                        name, rep, i + 1, len(queries), (time.time() - start) / 60))
            with open(out, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                writer.writerows(rows)
        summary(name)


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(CONFIGS)
    for n in chosen:
        if n not in CONFIGS:
            sys.exit("Unknown dataset: " + n)
    main(chosen)