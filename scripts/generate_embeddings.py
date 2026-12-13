"""Convert documents and a query into TF-IDF vectors for pvs_search."""

import argparse
import csv
from pathlib import Path


NGRAM_RANGE = (1, 2)


def read_documents(path):
    documents = path.read_text(encoding="utf-8-sig").splitlines()
    if not documents or any(not text.strip() for text in documents):
        raise ValueError("documents must contain one nonempty document per line")
    return documents


def fit_documents(documents, max_features):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range=NGRAM_RANGE, max_features=max_features)
    dataset = vectorizer.fit_transform(documents)
    for index, terms in enumerate(dataset.getnnz(axis=1), start=1):
        if terms == 0:
            raise ValueError(f"document on line {index} has no terms in the fitted vocabulary")
    return vectorizer, dataset


def csv_rows(vectors):
    for row in range(vectors.shape[0]):
        coordinates = ["0"] * vectors.shape[1]
        sparse_row = vectors.getrow(row)
        for column, value in zip(sparse_row.indices, sparse_row.data):
            coordinates[column] = f"{value:.9g}"
        yield coordinates


def write_vectors(path, vectors):
    with path.open("x", newline="", encoding="utf-8") as destination:
        csv.writer(destination).writerows(csv_rows(vectors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, help="UTF-8 file with one document per line")
    parser.add_argument("query", type=Path, help="UTF-8 file with one query line")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-features", type=int, default=384)
    args = parser.parse_args()
    if args.max_features <= 0:
        parser.error("--max-features must be positive")

    try:
        documents = read_documents(args.documents)
        queries = args.query.read_text(encoding="utf-8-sig").splitlines()
        if len(queries) != 1 or not queries[0].strip():
            raise ValueError("the query file must contain one nonempty line")

        vectorizer, dataset = fit_documents(documents, args.max_features)
        query = vectorizer.transform(queries)
        if query.nnz == 0:
            raise ValueError("the query has no terms in the document vocabulary")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = args.output_dir / "dataset.csv"
        query_path = args.output_dir / "query.csv"
        if dataset_path.exists() or query_path.exists():
            raise ValueError("output directory already contains dataset.csv or query.csv")

        write_vectors(dataset_path, dataset)
        write_vectors(query_path, query)
    except ImportError:
        parser.error("install scikit-learn with python -m pip install scikit-learn")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
