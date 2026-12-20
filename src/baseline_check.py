"""baseline_check.py - load the timing/plan grids and recompute the baseline metrics.

Our own implementation. Metric definitions follow the base paper's description:
  accuracy      = % of grid cells where the chosen plan is the fastest plan
  impact factor = mean over cells of (time of chosen plan / time of fastest plan)
Plan codes: 1 = index A, 2 = index B, 3 = covering index, 4 = collection scan.
Usage: python src/baseline_check.py data/uniform_g50_grids
"""
import glob
import os
import sys

import numpy as np

PLAN_NAMES = {1: "A", 2: "B", 3: "Cover", 4: "Coll"}


def load_time_grid(path):
    """Return array (G, G, 4): times in ms for plans A, B, Cover, Coll (NaN = missing)."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = []
            for cell in line.split(","):
                row.append([np.nan if t == "NULL" else float(t) for t in cell.split("|")])
            rows.append(row)
    return np.array(rows)


def load_plan_grid(path):
    """Return array (G, G) with the plan code MongoDB chose in each cell."""
    with open(path) as f:
        return np.array([[int(x) for x in line.split(",")] for line in f if line.strip()])


def load_repetitions(grid_dir):
    """Return a list of (repetition id, time grid, plan grid), sorted by file name."""
    reps = []
    for tf in sorted(glob.glob(os.path.join(grid_dir, "time_grid_*.txt"))):
        rep_id = os.path.basename(tf)[len("time_grid_"):-len(".txt")]
        pf = os.path.join(grid_dir, "plan_grid_" + rep_id + ".txt")
        reps.append((rep_id, load_time_grid(tf), load_plan_grid(pf)))
    return reps


def fastest_plan(times):
    """Plan code (1..4) with the lowest time in each cell. Ties go to the lower code."""
    return np.nanargmin(times, axis=2) + 1


def evaluate(times, chosen):
    """Return (accuracy in %, mean impact factor) for a grid of chosen plans."""
    best = fastest_plan(times)
    rows, cols = np.indices(best.shape)
    t_chosen = times[rows, cols, chosen - 1]
    t_best = times[rows, cols, best - 1]
    safe_best = np.where(t_best == 0, 1.0, t_best)
    factor = np.where(t_best == 0, 1.0, t_chosen / safe_best)
    accuracy = round(float((chosen == best).sum()) * 100 / chosen.size, 2)
    return accuracy, float(factor.mean())


def majority_plan(plan_grids):
    """Most common plan per cell across repetitions. Ties go to the first repetition."""
    stack = np.stack(plan_grids)
    out = np.zeros(stack.shape[1:], dtype=int)
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            vals = list(stack[:, r, c])
            out[r, c] = max(vals, key=lambda v: (vals.count(v), -vals.index(v)))
    return out


def main(grid_dir):
    reps = load_repetitions(grid_dir)
    print("Repetitions found: {}".format(len(reps)))
    for rep_id, times, chosen in reps:
        acc, imp = evaluate(times, chosen)
        print("  rep {}: accuracy {}%, impact factor {:.4f}".format(rep_id[:8], acc, imp))

    mean_times = np.mean(np.stack([r[1] for r in reps]), axis=0)
    chosen = majority_plan([r[2] for r in reps])
    acc, imp = evaluate(mean_times, chosen)
    best = fastest_plan(mean_times)
    print("Combined (average of repetitions, as in the baseline):")
    print("  Accuracy: {}%".format(acc))
    print("  Impact factor: {}".format(imp))
    print("  Cells where a collection scan is fastest: {}".format(int((best == 4).sum())))
    print("  Cells where MongoDB chose a collection scan: {}".format(int((chosen == 4).sum())))


if __name__ == "__main__":
    main(sys.argv[1])