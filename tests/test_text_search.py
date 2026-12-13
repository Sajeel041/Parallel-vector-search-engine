"""Run with python3 tests/test_text_search.py build/pvs_search."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "datasets" / "sample"
SEARCH = ROOT / "scripts" / "search_documents.py"
GENERATE = ROOT / "scripts" / "generate_embeddings.py"


def run(*command):
    return subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def test_saved_index(engine):
    with TemporaryDirectory() as work:
        directory = Path(work)
        source = directory / "source documents.txt"
        source.write_bytes((DEMO / "documents.txt").read_bytes())
        index = directory / "saved index"
        run(sys.executable, SEARCH, "build", source, index)
        source.unlink()

        original = directory / "one shot"
        run(sys.executable, GENERATE, DEMO / "documents.txt", DEMO / "query.txt", original)
        assert (index / "dataset.csv").read_bytes() == (original / "dataset.csv").read_bytes()
        baseline = run(engine, original / "dataset.csv", original / "query.csv", "3")
        best = next(csv.DictReader(baseline.splitlines()))

        first = (DEMO / "query.txt").read_text(encoding="utf-8").strip()
        second = "benchmark speedup median serial runtime"
        unknown = "zzzxxyyqq"
        queries = directory / "queries.txt"
        queries.write_text(f"{first}\n{unknown}\n{second}\n", encoding="utf-8")
        common = (sys.executable, SEARCH, "search", index, "--engine", engine)
        results = run(*common, "--queries", queries)
        parallel = run(*common, "--query", first, "--query", unknown, "--query", second,
                       "--strategy", "local", "--threads", "4", "--schedule", "dynamic")
        assert results == parallel
        sections = results.splitlines()
        assert sections[1].startswith(f"  [{best['id']}] {float(best['score']):.6f}  ")
        assert sections[1].endswith((DEMO / "documents.txt").read_text(encoding="utf-8").splitlines()[2])
        assert sections[sections.index(unknown) + 1] == "  No matching terms"
        assert sections[sections.index(second) + 1].startswith("  [5] ")


def test_directory_vectors(engine):
    with TemporaryDirectory() as work:
        directory = Path(work)
        documents = directory / "documents"
        documents.mkdir()
        (documents / "03 Fern.txt").write_text("fern frond\n", encoding="utf-8")
        (documents / "01 Apple.txt").write_text("apple apple\n\nbanana\n", encoding="utf-8")
        (documents / "02 Banana.txt").write_text("banana leaf\n", encoding="utf-8")
        index = directory / "index"
        run(sys.executable, SEARCH, "build", documents, index)

        output = run(sys.executable, SEARCH, "search", index, "--engine", engine,
                     "--query", "apple", "--top-k", "3", "--show-vectors").splitlines()
        assert output[1].startswith("  [0] ") and "01 Apple.txt" in output[1]
        assert output[3].startswith("  [1] 0.000000") and "02 Banana.txt" in output[3]
        assert output[5].startswith("  [2] 0.000000") and "03 Fern.txt" in output[5]
        returned = [json.loads(line.split(": ", 1)[1]) for line in output[2::2]]
        with (index / "dataset.csv").open(newline="", encoding="utf-8") as stored:
            assert returned == [[float(value) for value in row] for row in csv.reader(stored)]


if __name__ == "__main__":
    engine_path = Path(sys.argv[1]).resolve()
    test_saved_index(engine_path)
    test_directory_vectors(engine_path)
    print("Saved text search matches the single-query reference and returns the stored vectors.")
