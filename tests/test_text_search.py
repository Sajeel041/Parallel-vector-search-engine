"""Run with python3 tests/test_text_search.py build/pvs_search."""

import csv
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


if __name__ == "__main__":
    engine_path = Path(sys.argv[1]).resolve()
    test_saved_index(engine_path)
    print("Saved text search matches the single-query reference.")
