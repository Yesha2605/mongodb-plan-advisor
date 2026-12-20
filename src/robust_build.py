"""robust_build.py - build extra datasets and query workloads for the robustness and scale tests.

Our own implementation. Everything goes into a separate database (advisor_exp), so the
baseline collections in experiment0 are never touched. All randomness is seeded.
Usage (from the project root): python src/robust_build.py
"""
import csv
import os

import numpy as np

DB_NAME = "advisor_exp"
QUERY_DIR = "data/robust"
GRID = 10
REPS = 2
CONFIGS = {  # name: (distribution of field b, number of documents, seed)
    "uniform_100k": ("uniform", 100_000, 11),
    "linear_100k": ("linear", 100_000, 12),
    "normal_100k": ("normal", 100_000, 13),
    "zipf_100k": ("zipf", 100_000, 14),
    "uniform_500k": ("uniform", 500_000, 15),
}


def make_dataset(dist, n, seed):
    """Return integer arrays (a, b). Field a is always a uniform permutation of 0..n-1.
    Field b follows the requested distribution."""
    rng = np.random.default_rng(seed)
    a = rng.permutation(n)
    if dist == "uniform":
        b = rng.permutation(n)
    elif dist == "linear":  # density grows linearly with the value
        p = np.arange(n, dtype=float)
        p /= p.sum()
        b = rng.choice(n, size=n, p=p)
    elif dist == "normal":  # bell curve in the middle, sd = 12% of the value range
        x = np.arange(n)
        p = np.exp(-0.5 * ((x - n / 2) / (0.12 * n)) ** 2)
        p /= p.sum()
        b = rng.choice(n, size=n, p=p)
    elif dist == "zipf":  # heavy tail: density ~ 1 / (value + n/20)^2
        x = np.arange(n - n // 20) + n / 20.0
        p = x ** -2.0
        p /= p.sum()
        b = rng.choice(len(p), size=n, p=p)
    else:
        raise ValueError(dist)
    return a.astype(np.int64), np.asarray(b, dtype=np.int64)


def range_for_selectivity(sorted_vals, s, rng):
    """Pick a half-open value range [lo, hi) that holds about a fraction s of the documents."""
    n = len(sorted_vals)
    k = max(1, int(round(s * n)))
    start = int(rng.integers(0, n - k + 1))
    lo = int(sorted_vals[start])
    hi = int(sorted_vals[start + k]) if start + k < n else int(sorted_vals[-1]) + 1
    return lo, hi


def exact_selectivity(sorted_vals, lo, hi):
    pos_hi = np.searchsorted(sorted_vals, hi, side="left")
    pos_lo = np.searchsorted(sorted_vals, lo, side="left")
    return (pos_hi - pos_lo) / len(sorted_vals)


def make_queries(a_sorted, b_sorted, grid, seed):
    """One query per grid cell. Rows: a_lo, a_hi, b_lo, b_hi, b_i, a_i, sel_a, sel_b."""
    rng = np.random.default_rng(seed)
    rows = []
    for b_i in range(grid):
        for a_i in range(grid):
            s_a = (a_i + rng.random()) / grid
            s_b = (b_i + rng.random()) / grid
            a_lo, a_hi = range_for_selectivity(a_sorted, s_a, rng)
            b_lo, b_hi = range_for_selectivity(b_sorted, s_b, rng)
            rows.append((a_lo, a_hi, b_lo, b_hi, b_i, a_i,
                         exact_selectivity(a_sorted, a_lo, a_hi),
                         exact_selectivity(b_sorted, b_lo, b_hi)))
    return rows


def save_queries(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["a_lo", "a_hi", "b_lo", "b_hi", "b_i", "a_i", "sel_a", "sel_b"])
        writer.writerows(rows)


def build_collection(client, name, a, b):
    coll = client[DB_NAME][name]
    coll.drop()
    step = 20000
    for i in range(0, len(a), step):
        coll.insert_many([{"a": int(x), "b": int(y)} for x, y in zip(a[i:i + step], b[i:i + step])])
    coll.create_index("a", name="aIdx")
    coll.create_index("b", name="bIdx")
    coll.create_index([("a", 1), ("b", 1)], name="coverIdx")
    return coll


def main():
    from pymongo import MongoClient
    client = MongoClient("mongodb://localhost/")
    for name, (dist, n, seed) in CONFIGS.items():
        a, b = make_dataset(dist, n, seed)
        coll = build_collection(client, name, a, b)
        a_sorted, b_sorted = np.sort(a), np.sort(b)
        in_cell = []
        for rep in range(REPS):
            rows = make_queries(a_sorted, b_sorted, GRID, seed * 100 + rep)
            save_queries(rows, os.path.join(QUERY_DIR, "queries_{}_rep{}.csv".format(name, rep)))
            for r in rows:
                in_cell.append(int(r[6] * GRID) == r[5] and int(r[7] * GRID) == r[4])
        print("{:<14} docs {:>7}  indexes {}  queries per repetition {}  in nominal grid cell {:.0%}".format(
            name, coll.count_documents({}), sorted(coll.index_information().keys()),
            GRID * GRID, np.mean(in_cell)))
    print("Queries saved in " + QUERY_DIR)


if __name__ == "__main__":
    main()