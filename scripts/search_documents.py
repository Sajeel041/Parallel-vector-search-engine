"""Build a reusable TF-IDF index and rank its documents with pvs_search."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_embeddings import NGRAM_RANGE, csv_rows, fit_documents, read_documents, write_vectors


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_index(args):
    if args.index.exists():
        raise ValueError(f"index directory already exists: {args.index}")

    documents = read_documents(args.documents)
    vectorizer, dataset = fit_documents(documents, args.max_features)
    model = {
        "version": 1,
        "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
    }
    args.index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.index.parent, prefix=".text-index-") as staging:
        stage = Path(staging)
        write_vectors(stage / "dataset.csv", dataset)
        (stage / "documents.txt").write_text("\n".join(documents) + "\n", encoding="utf-8")
        (stage / "model.json").write_text(json.dumps(model) + "\n", encoding="utf-8")
        stage.rename(args.index)
    print(f"Indexed {len(documents)} documents with {dataset.shape[1]} features in {args.index}")


def query_vectors(model, queries):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    if model["version"] != 1:
        raise ValueError("unsupported text index version")
    counts = CountVectorizer(ngram_range=NGRAM_RANGE, vocabulary=model["vocabulary"])
    weighted = counts.transform(queries).astype(float).multiply(model["idf"]).tocsr()
    return normalize(weighted, copy=False)


def rank_queries(args, queries, vectors, documents):
    matches = [[] for _ in queries]
    valid_queries = [i for i, count in enumerate(vectors.getnnz(axis=1)) if count > 0]
    if not valid_queries:
        return matches

    rows = io.StringIO()
    csv.writer(rows).writerows(csv_rows(vectors[valid_queries]))
    command = [
        str(args.engine.resolve()), "--batch", str(args.index / "dataset.csv"), "-",
        str(args.top_k), args.strategy,
    ]
    if args.strategy != "serial":
        command.extend([str(args.threads), args.schedule])
    result = subprocess.run(command, input=rows.getvalue(), capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"pvs_search exited with {result.returncode}")

    reader = csv.DictReader(io.StringIO(result.stdout))
    if reader.fieldnames != ["query_id", "id", "score"]:
        raise ValueError("unexpected search output. Rebuild pvs_search with batch support")
    for row in reader:
        score = float(row["score"])
        if score > 0:
            document_id = int(row["id"])
            query_id = valid_queries[int(row["query_id"])]
            matches[query_id].append((document_id, score, documents[document_id]))
    return matches


def search_index(args):
    queries = args.query
    if args.queries:
        queries = args.queries.read_text(encoding="utf-8-sig").splitlines()
    if not queries or any(not query.strip() for query in queries):
        raise ValueError("provide at least one query, with no blank lines")

    documents = read_documents(args.index / "documents.txt")
    model = json.loads((args.index / "model.json").read_text(encoding="utf-8"))
    vectors = query_vectors(model, queries)
    matches = rank_queries(args, queries, vectors, documents)
    for query, ranked in zip(queries, matches):
        print(query)
        for document_id, score, document in ranked:
            print(f"  [{document_id}] {score:.6f}  {document}")
        if not ranked:
            print("  No matching terms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="index a document file once")
    build.add_argument("documents", type=Path, help="UTF-8 file with one document per line")
    build.add_argument("index", type=Path, help="new directory for the saved index")
    build.add_argument("--max-features", type=positive_int, default=384)
    build.set_defaults(run=build_index)

    search = commands.add_parser("search", help="run queries against a saved index")
    search.add_argument("index", type=Path)
    queries = search.add_mutually_exclusive_group(required=True)
    queries.add_argument("--query", action="append", help="query text (repeat to search a batch)")
    queries.add_argument("--queries", type=Path, help="UTF-8 file with one query per line")
    search.add_argument("--top-k", type=positive_int, default=3)
    search.add_argument("--engine", type=Path, default=Path("build/pvs_search"))
    search.add_argument("--strategy", choices=("serial", "local", "shared"), default="serial")
    search.add_argument("--threads", type=positive_int, default=4)
    search.add_argument("--schedule", choices=("static", "dynamic"), default="static")
    search.set_defaults(run=search_index)

    args = parser.parse_args()
    try:
        args.run(args)
    except ImportError:
        parser.error("install scikit-learn with python -m pip install scikit-learn")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
