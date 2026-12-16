"""Compare two sizes of the same saved WikiText-2 passage index."""

import argparse
import csv
import json
import os
from itertools import islice, product
from pathlib import Path
from tempfile import TemporaryDirectory

from search_documents import DEFAULT_INDEX, query_vectors, read_queries, run_engine, write_vectors


ROW_COUNTS = (8_000, 15_805)
DIMENSIONS = 8_192
TOP_K = 3
REPETITIONS = 5
THREAD_COUNTS = (1, 2, 4)
SCHEDULES = ("static", "dynamic", "guided")


def check_timings(path, rows, query_count):
    configurations = {("serial", "none", 1)} | set(
        product(("shared", "local"), SCHEDULES, THREAD_COUNTS)
    )
    pending = set(product(range(query_count), range(1, REPETITIONS + 1), configurations))
    with path.open(newline="", encoding="utf-8") as source:
        for entry in csv.DictReader(source):
            if (int(entry["rows"]), int(entry["dimensions"]), int(entry["k"])) != (
                rows, DIMENSIONS, TOP_K
            ):
                raise ValueError(f"Unexpected workload in {path.name}")
            requested = int(entry["threads_requested"])
            if int(entry["threads_used"]) != requested:
                raise ValueError(f"OpenMP did not use all {requested} requested threads in {path.name}")
            config = (entry["strategy"], entry["schedule"], requested)
            trial = (int(entry["query_id"]), int(entry["trial"]), config)
            if trial not in pending:
                raise ValueError(f"Unexpected or duplicate benchmark trial in {path.name}: {trial}")
            pending.remove(trial)
    if pending:
        raise ValueError(f"{path.name} is missing {len(pending)} expected benchmark trials")


def benchmark(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}. Choose a new --output path.")

    index = args.index.resolve(strict=True)
    dataset = index / "dataset.csv"
    queries = read_queries(args.queries)
    model = json.loads((index / "model.json").read_text(encoding="utf-8"))
    if len(model["vocabulary"]) != DIMENSIONS or len(model.get("passages", [])) != ROW_COUNTS[1]:
        raise ValueError(f"Expected a saved index with {ROW_COUNTS[1]:,} passages and {DIMENSIONS:,} features")
    engine = args.benchmark_engine.resolve(strict=True)

    from plot_results import plot_experiments, read_timings

    vectors = query_vectors(model, queries)
    for number, terms in enumerate(vectors.getnnz(axis=1), start=1):
        if terms == 0:
            raise ValueError(f"Query {number} has no terms in the saved vocabulary")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".wikitext-benchmark-") as work:
        work = Path(work)
        subset = work / "subset.csv"
        staged = work / "results"
        staged.mkdir()
        with dataset.open("rb") as source, subset.open("wb") as destination:
            destination.writelines(islice(source, ROW_COUNTS[0]))

        query_path = staged / "query-vectors.csv"
        write_vectors(query_path, vectors)
        with (staged / "queries.csv").open("w", newline="", encoding="utf-8") as destination:
            writer = csv.writer(destination)
            writer.writerow(["query_id", "query"])
            writer.writerows(enumerate(queries))

        env = {**os.environ, "OMP_DYNAMIC": "FALSE"}
        timings = []
        for rows, path in zip(ROW_COUNTS, (subset, dataset)):
            print(f"Benchmarking {rows:,} WikiText passages at {DIMENSIONS:,} dimensions", flush=True)
            csv_path = staged / f"timings-{rows}.csv"
            command = [str(engine), "--csv", str(path), str(query_path),
                       *map(str, (TOP_K, REPETITIONS, *THREAD_COUNTS))]
            csv_path.write_text(run_engine(command, env=env), encoding="utf-8")
            check_timings(csv_path, rows, len(queries))
            timings.append(csv_path)

        with (staged / "summary.csv").open("w", newline="", encoding="utf-8") as summary:
            plot_experiments(read_timings(timings), staged / "comparison.png",
                             title="WikiText-2 passage search at two index sizes", summary=summary,
                             schedule_output=staged / "heap-and-schedule-comparison.png")
        staged.rename(output)
    print(f"Saved WikiText-2 benchmark in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--queries", type=Path, default=Path("datasets/sample/wikitext-benchmark-queries.txt"))
    parser.add_argument("--benchmark-engine", type=Path, default=Path("build/benchmarks/pvs_benchmark"))
    parser.add_argument("--output", type=Path, default=Path("results/generated/wikitext-scaling"))
    args = parser.parse_args()
    try:
        benchmark(args)
    except ImportError:
        parser.error("install the benchmark dependencies with python3 -m pip install scikit-learn matplotlib")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
