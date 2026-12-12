"""Generate a seeded dataset and query for the search CLI."""

import argparse
import csv
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 0 or args.dimensions <= 0:
        parser.error("--rows must be nonnegative and --dimensions must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "dataset.csv"
    query_path = args.output_dir / "query.csv"
    if dataset_path.exists() or query_path.exists():
        parser.error("output directory already contains dataset.csv or query.csv")

    rng = random.Random(args.seed)

    def vector():
        return [f"{rng.uniform(-1, 1):.8g}" for _ in range(args.dimensions)]

    with dataset_path.open("x", newline="", encoding="utf-8") as dataset:
        writer = csv.writer(dataset)
        for _ in range(args.rows):
            writer.writerow(vector())
    with query_path.open("x", newline="", encoding="utf-8") as query:
        csv.writer(query).writerow(vector())


if __name__ == "__main__":
    main()
