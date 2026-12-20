"""load_baseline_collection.py - create the 100,000-document collection used by live_validation.py
and overhead_check.py, from the dataset file in this repository.

Reads data/uniform_g50_dataset/uniform_dist.txt (one "a,b" pair per line) and creates the indexes
aIdx (a), bIdx (b) and coverIdx (a, b). By default it does nothing if the collection already holds
documents; use --force to drop and rebuild it.
Usage (from the project root): python src/load_baseline_collection.py [--db NAME] [--collection NAME] [--force]
"""
import argparse

import numpy as np
from pymongo import MongoClient

DATASET = "data/uniform_g50_dataset/uniform_dist.txt"


def main():
    parser = argparse.ArgumentParser(description="Load the baseline dataset into MongoDB.")
    parser.add_argument("--db", default="experiment0")
    parser.add_argument("--collection", default="uniform")
    parser.add_argument("--force", action="store_true",
                        help="drop and rebuild the collection if it already holds documents")
    args = parser.parse_args()

    coll = MongoClient("mongodb://localhost/")[args.db][args.collection]
    existing = coll.count_documents({})
    if existing and not args.force:
        print("{}.{} already holds {} documents. Nothing changed (use --force to rebuild)."
              .format(args.db, args.collection, existing))
        return

    data = np.loadtxt(DATASET, delimiter=",", dtype=np.int64)
    coll.drop()
    step = 20000
    for i in range(0, len(data), step):
        coll.insert_many([{"a": int(a), "b": int(b)} for a, b in data[i:i + step]])
    coll.create_index("a", name="aIdx")
    coll.create_index("b", name="bIdx")
    coll.create_index([("a", 1), ("b", 1)], name="coverIdx")
    print("Loaded {} documents into {}.{}; indexes: {}".format(
        coll.count_documents({}), args.db, args.collection, sorted(coll.index_information().keys())))


if __name__ == "__main__":
    main()