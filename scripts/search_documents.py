"""Build a reusable TF-IDF index and rank its documents with pvs_search."""

import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import shorten

from chunk_documents import passages
from generate_embeddings import NGRAM_RANGE, csv_rows, fit_documents, read_documents, write_vectors


DEFAULT_INDEX = Path("embedings/wikitext2")
RESULT_NAME = re.compile(r"Result ([1-9][0-9]*)")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def read_corpus(source, chunk_words, overlap_words):
    if not source.is_dir():
        if chunk_words:
            raise ValueError("passage indexing requires a directory with one file per document")
        return read_documents(source), None, None, None

    paths = sorted(path for path in source.glob("*.txt") if path.is_file())
    if not paths:
        raise ValueError("document directory must contain at least one .txt file")

    documents = []
    names = []
    locations = []
    indexing_text = []
    for path in paths:
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            raise ValueError(f"document is empty: {path}")
        if not chunk_words:
            documents.append(" ".join(text.split()))
            names.append(path.name)
            continue

        first_line, _, remaining = text.partition("\n")
        title = path.stem
        if first_line.startswith("# "):
            title = first_line[2:].strip()
            text = remaining
        for number, (section, body) in enumerate(passages(text, chunk_words, overlap_words), start=1):
            documents.append(body)
            indexing_text.append(f"{title} {section} {body}")
            locations.append({
                "source": path.name, "title": title, "section": section, "passage": number
            })

    if chunk_words:
        if not locations:
            raise ValueError("document directory has no text passages")
        return documents, None, locations, indexing_text
    return documents, names, None, None


def build_index(args):
    if args.index.exists():
        raise ValueError(f"index directory already exists: {args.index}")

    overlap = args.overlap_words
    if args.chunk_words:
        if overlap is None:
            overlap = min(30, args.chunk_words // 6)
        if not 0 <= overlap < args.chunk_words:
            raise ValueError("--overlap-words must be nonnegative and smaller than --chunk-words")
    elif overlap is not None:
        raise ValueError("--overlap-words requires --chunk-words")
    documents, names, locations, indexing_text = read_corpus(
        args.documents, args.chunk_words, overlap
    )
    vectorizer, dataset = fit_documents(indexing_text or documents, args.max_features)
    model = {
        "version": 1,
        "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
    }
    if names is not None:
        model["document_names"] = names
    if locations is not None:
        model["passages"] = locations
    args.index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.index.parent, prefix=".text-index-") as staging:
        stage = Path(staging)
        write_vectors(stage / "dataset.csv", dataset)
        (stage / "documents.txt").write_text("\n".join(documents) + "\n", encoding="utf-8")
        (stage / "model.json").write_text(json.dumps(model) + "\n", encoding="utf-8")
        stage.rename(args.index)
    unit = "passages" if locations is not None else "documents"
    print(f"Indexed {len(documents)} {unit} with {dataset.shape[1]} features in {args.index}")


def query_vectors(model, queries):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    if model["version"] != 1:
        raise ValueError("unsupported text index version")
    counts = CountVectorizer(ngram_range=NGRAM_RANGE, vocabulary=model["vocabulary"])
    weighted = counts.transform(queries).astype(float).multiply(model["idf"]).tocsr()
    return normalize(weighted, copy=False)


def run_engine(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{Path(command[0]).name} exited with {result.returncode}")
    return result.stdout


def reserve_report_directory(output):
    numbers = (
        int(match[1]) for entry in output.iterdir()
        if (match := RESULT_NAME.fullmatch(entry.name))
    )
    number = max(numbers, default=0) + 1
    while True:
        report = output / f"Result {number}"
        try:
            report.mkdir()
            return report
        except FileExistsError:
            number += 1


def schedule_chart_path(chart):
    return chart.with_name(f"{chart.stem} - Heap and Schedule Comparison.png")


def benchmark_queries(args, vectors, queries):
    try:
        from plot_results import plot_experiments, read_timings
    except ImportError as error:
        raise ValueError("install Matplotlib with python -m pip install matplotlib") from error

    output = args.results_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".benchmark-") as work:
        stage = Path(work)
        queries_path = stage / "query-vectors.csv"
        rankings_path = stage / "rankings.csv"
        write_vectors(queries_path, vectors)
        command = [
            str(args.benchmark_engine.resolve()), "--csv", "--rankings", str(rankings_path),
            str((args.index / "dataset.csv").resolve()), str(queries_path),
            str(args.top_k), str(args.repetitions), str(args.threads),
        ]
        timing_csv = stage / "timings.csv"
        timing_csv.write_text(run_engine(command), encoding="utf-8")
        rankings = rankings_path.read_text(encoding="utf-8")
        with (stage / "queries.csv").open("w", encoding="utf-8", newline="") as source:
            writer = csv.writer(source)
            writer.writerow(["query_id", "query"])
            writer.writerows(enumerate(queries))

        report = reserve_report_directory(output)
        chart_name = f"{report.name} - Query K{args.top_k}.png"
        schedule_chart = schedule_chart_path(stage / chart_name)
        files = (chart_name, schedule_chart.name, "timings.csv", "summary.csv", "queries.csv")
        try:
            with (stage / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
                plot_experiments(read_timings([timing_csv]), stage / chart_name,
                                 title=f"{report.name} · Serial vs. parallel search", summary=summary,
                                 schedule_output=schedule_chart)
            for name in files:
                (stage / name).rename(report / name)
        except BaseException:
            for name in files:
                (report / name).unlink(missing_ok=True)
            report.rmdir()
            raise
    return rankings, report / chart_name


def rank_queries(args, queries, vectors, documents):
    matches = [[] for _ in queries]
    valid_queries = [i for i, count in enumerate(vectors.getnnz(axis=1)) if count > 0]
    if not valid_queries:
        return matches, None

    selected = vectors[valid_queries]
    chart = None
    if args.benchmark:
        rankings, chart = benchmark_queries(args, selected, [queries[i] for i in valid_queries])
    else:
        rows = io.StringIO()
        csv.writer(rows).writerows(csv_rows(selected))
        command = [
            str(args.engine.resolve()), "--batch", str((args.index / "dataset.csv").resolve()), "-",
            str(args.top_k), args.strategy,
        ]
        if args.strategy != "serial":
            command.extend([str(args.threads), args.schedule])
        rankings = run_engine(command, input=rows.getvalue())

    reader = csv.DictReader(io.StringIO(rankings))
    if reader.fieldnames != ["query_id", "id", "score"]:
        raise ValueError("unexpected search output. Rebuild pvs_search with batch support")
    for row in reader:
        score = float(row["score"])
        if score > 0 or args.show_vectors:
            document_id = int(row["id"])
            query_id = valid_queries[int(row["query_id"])]
            matches[query_id].append((document_id, score, documents[document_id]))
    return matches, chart


def read_stored_vectors(path, matches):
    wanted = {document_id for ranked in matches for document_id, _, _ in ranked}
    stored = {}
    if not wanted:
        return stored

    with path.open(newline="", encoding="utf-8") as source:
        for document_id, row in enumerate(csv.reader(source)):
            if document_id in wanted:
                stored[document_id] = [float(value) for value in row]
                if len(stored) == len(wanted):
                    return stored
    raise ValueError("the index is missing a returned document vector")


def read_queries(path):
    queries = path.read_text(encoding="utf-8-sig").splitlines()
    if not queries or any(not query.strip() for query in queries):
        raise ValueError("query file must contain one nonempty query per line")
    return queries


def embed_queries(args):
    model = json.loads((args.index / "model.json").read_text(encoding="utf-8"))
    queries = read_queries(args.queries)
    vectors = query_vectors(model, queries)
    for number, terms in enumerate(vectors.getnnz(axis=1), start=1):
        if terms == 0:
            raise ValueError(f"query on line {number} has no terms in the index vocabulary")
    write_vectors(args.output, vectors)


def search_index(args):
    queries = read_queries(args.queries) if args.queries else args.query
    if not queries or any(not query.strip() for query in queries):
        raise ValueError("provide at least one query, with no blank lines")

    documents = read_documents(args.index / "documents.txt")
    model = json.loads((args.index / "model.json").read_text(encoding="utf-8"))
    vectors = query_vectors(model, queries)
    matches, chart = rank_queries(args, queries, vectors, documents)
    stored = read_stored_vectors(args.index / "dataset.csv", matches) if args.show_vectors else {}
    names = model.get("document_names")
    locations = model.get("passages")
    for query, ranked in zip(queries, matches):
        print(query)
        for document_id, score, document in ranked:
            if locations is not None:
                location = locations[document_id]
                label = f"{location['title']} / {location['section']} / passage {location['passage']}"
            else:
                label = document if names is None else f"{names[document_id]}  {shorten(document, width=140)}"
            print(f"  [{document_id}] {score:.6f}  {label}")
            if locations is not None:
                print(f"    {document}")
            if args.show_vectors:
                print(f"    vector: {json.dumps(stored[document_id])}")
        if not ranked:
            print("  No matching terms")
    if chart is not None:
        print(f"Saved benchmark chart at {chart}")
        print(f"Saved heap and schedule chart at {schedule_chart_path(chart)}")
    elif args.benchmark:
        print("Benchmark requires a query with at least one term in the index vocabulary.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="index a document file once")
    build.add_argument("documents", type=Path, help="UTF-8 file with one document per line or a .txt directory")
    build.add_argument("index", type=Path, help="new directory for the saved index")
    build.add_argument("--max-features", type=positive_int, default=384)
    build.add_argument("--chunk-words", type=positive_int, help="maximum passage length in words")
    build.add_argument("--overlap-words", type=int, help="maximum sentence overlap between passages")
    build.set_defaults(run=build_index)

    search = commands.add_parser("search", help="run queries against a saved index")
    search.add_argument("index", type=Path, nargs="?", default=DEFAULT_INDEX,
                        help=f"saved index directory (default: {DEFAULT_INDEX.as_posix()})")
    queries = search.add_mutually_exclusive_group(required=True)
    queries.add_argument("--query", action="append", help="query text (repeat to search a batch)")
    queries.add_argument("--queries", type=Path, help="UTF-8 file with one query per line")
    search.add_argument("--top-k", type=positive_int, default=3)
    search.add_argument("--show-vectors", action="store_true", help="print the stored vector for each top-K result")
    search.add_argument("--engine", type=Path, default=Path("build/pvs_search"))
    search.add_argument("--strategy", choices=("serial", "local", "shared"), default="serial")
    search.add_argument("--threads", type=positive_int, default=4)
    search.add_argument("--schedule", choices=("static", "dynamic", "guided"), default="static")
    search.add_argument("--benchmark", action="store_true", help="compare serial and OpenMP search and save a chart")
    search.add_argument("--benchmark-engine", type=Path, default=Path("build/benchmarks/pvs_benchmark"))
    search.add_argument("--repetitions", type=positive_int, default=5, help="timed runs per benchmark configuration")
    search.add_argument("--results-dir", type=Path, default=Path("results/generated"))
    search.set_defaults(run=search_index)

    embed = commands.add_parser("embed-queries", help="export query vectors in index vocabulary order")
    embed.add_argument("index", type=Path)
    embed.add_argument("queries", type=Path, help="UTF-8 file with one query per line")
    embed.add_argument("output", type=Path, help="new CSV file for the query vectors")
    embed.set_defaults(run=embed_queries)

    args = parser.parse_args()
    try:
        args.run(args)
    except ImportError:
        parser.error("install scikit-learn with python -m pip install scikit-learn")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
