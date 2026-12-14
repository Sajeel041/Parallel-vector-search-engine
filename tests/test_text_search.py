"""Run with python3 tests/test_text_search.py build/pvs_search."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SEARCH = ROOT / "scripts" / "search_documents.py"
GENERATE = ROOT / "scripts" / "generate_embeddings.py"


def test_wikitext_boundaries():
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_wikitext import articles

    raw = ["", " = Hockey statistics = \n", "", "Table body", " = Position ; GP = \n",
           "Games played", "", " = = History = = \n", "", "Team history", "",
           " = Another article = \n", "", "Article body"]
    assert list(articles(raw)) == [
        ("Hockey statistics", ["Table body", "= Position ; GP =", "Games played",
                               "## History", "Team history"]),
        ("Another article", ["Article body"]),
    ]


def run(*command):
    return subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def test_saved_index(engine):
    with TemporaryDirectory() as work:
        directory = Path(work)
        documents = [
            "Telescope mirrors collect faint moonlight.",
            "Saturn rings contain ice and dust.",
            "A spacecraft probe enters Jupiter orbit.",
        ]
        first = "telescope mirrors collect light"
        second = "spacecraft probe orbit"
        unknown = "zzzxxyyqq"
        source = directory / "source documents.txt"
        source.write_text("\n".join(documents) + "\n", encoding="utf-8")
        single_query = directory / "query.txt"
        single_query.write_text(first + "\n", encoding="utf-8")
        index = directory / "saved index"
        run(sys.executable, SEARCH, "build", source, index)

        original = directory / "one shot"
        run(sys.executable, GENERATE, source, single_query, original)
        source.unlink()
        assert (index / "dataset.csv").read_bytes() == (original / "dataset.csv").read_bytes()
        baseline = run(engine, original / "dataset.csv", original / "query.csv", "3")
        best = next(csv.DictReader(baseline.splitlines()))
        exported = directory / "exported-query.csv"
        run(sys.executable, SEARCH, "embed-queries", index, single_query, exported)
        assert exported.read_bytes() == (original / "query.csv").read_bytes()

        queries = directory / "queries.txt"
        queries.write_text(f"{first}\n{unknown}\n{second}\n", encoding="utf-8")
        common = (sys.executable, SEARCH, "search", index, "--engine", engine)
        results = run(*common, "--queries", queries)
        parallel = run(*common, "--query", first, "--query", unknown, "--query", second,
                       "--strategy", "local", "--threads", "4", "--schedule", "guided")
        assert results == parallel
        sections = results.splitlines()
        assert sections[1].startswith(f"  [{best['id']}] {float(best['score']):.6f}  ")
        assert sections[1].endswith(documents[0])
        assert sections[sections.index(unknown) + 1] == "  No matching terms"
        assert sections[sections.index(second) + 1].startswith("  [2] ")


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


def test_passage_index(engine):
    with TemporaryDirectory() as work:
        directory = Path(work)
        documents = directory / "articles"
        documents.mkdir()
        (documents / "space.txt").write_text(
            "# Astronomy\n\n## Planets\n\n"
            "Mercury has a rocky surface. Mercury moves swiftly.\n\n"
            "Venus has a thick atmosphere.\n\n"
            "## Telescopes\n\nA telescope collects reflected light.\n", encoding="utf-8"
        )
        index = directory / "index"
        run(sys.executable, SEARCH, "build", documents, index, "--chunk-words", "10",
            "--overlap-words", "3")
        model = json.loads((index / "model.json").read_text(encoding="utf-8"))
        bodies = (index / "documents.txt").read_text(encoding="utf-8").splitlines()
        assert len(bodies) == len(model["passages"]) == 3
        assert all(len(body.split()) <= 10 for body in bodies)
        assert bodies[1].startswith("Mercury moves swiftly. Venus")
        assert model["passages"][2]["section"] == "Telescopes"

        output = run(sys.executable, SEARCH, "search", index, "--engine", engine,
                     "--query", "telescope reflected light", "--top-k", "1").splitlines()
        assert output[1].endswith("Astronomy / Telescopes / passage 3")
        assert output[2].strip() == "A telescope collects reflected light."


def test_query_benchmark(engine, benchmark):
    with TemporaryDirectory() as work:
        directory = Path(work)
        source = directory / "source.txt"
        source.write_text("Jupiter has moons\nJupiter has rings\nJupiter is a giant planet\n", encoding="utf-8")
        index = directory / "index"
        run(sys.executable, SEARCH, "build", source, index)
        reports = directory / "reports"
        common = (sys.executable, SEARCH, "search", index, "--query", "Jupiter")
        expected_cases = {("serial", "none")} | {
            (heap, schedule)
            for heap in ("shared", "local")
            for schedule in ("static", "dynamic", "guided")
        }

        for number, k in ((1, 1), (2, 3), (6, 3)):
            if number == 6:
                for previous in range(3, 6):
                    (reports / f"Result {previous}").mkdir()
            reference = run(*common, "--top-k", str(k), "--engine", engine)
            result = run(*common, "--top-k", str(k), "--benchmark", "--threads", "2",
                         "--repetitions", "2", "--benchmark-engine", benchmark, "--results-dir", reports)
            ranked, _, chart_path = result.partition("Saved benchmark chart at ")
            assert ranked == reference
            assert sum(line.startswith("  [") for line in ranked.splitlines()) == k
            comparison_path, detail_line = chart_path.splitlines()
            chart = Path(comparison_path)
            report = chart.parent
            assert report == reports.resolve() / f"Result {number}"
            assert chart.name == f"Result {number} - Query K{k}.png"
            assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            detail = report / f"Result {number} - Query K{k} - Heap and Schedule Comparison.png"
            assert detail_line == f"Saved heap and schedule chart at {detail}"
            assert detail.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert (report / "summary.csv").is_file()
            with (report / "queries.csv").open(newline="", encoding="utf-8") as query_file:
                assert list(csv.DictReader(query_file)) == [{"query_id": "0", "query": "Jupiter"}]
            with (report / "timings.csv").open(newline="", encoding="utf-8") as source_csv:
                trials = list(csv.DictReader(source_csv))
            assert len(trials) == 14
            assert {row["k"] for row in trials} == {str(k)}
            assert {(row["strategy"], row["schedule"]) for row in trials} == expected_cases

        assert {path.name for path in reports.iterdir()} == {f"Result {number}" for number in range(1, 7)}


if __name__ == "__main__":
    engine_path = Path(sys.argv[1]).resolve()
    test_wikitext_boundaries()
    test_saved_index(engine_path)
    test_directory_vectors(engine_path)
    test_passage_index(engine_path)
    if len(sys.argv) > 2:
        test_query_benchmark(engine_path, Path(sys.argv[2]).resolve())
    print("Saved text search verified for whole documents and section-aware passages.")
