"""Extract article and section text from a WikiText-2 Raw Parquet split."""

import argparse
import re
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory


HEADING = re.compile(r"^(=+(?:\s+=+)*)\s+(.+?)\s+(=+(?:\s+=+)*)$")


def articles(rows):
    title = None
    blocks = []
    lines = (line.strip() for row in rows for line in (row.splitlines() or ("",)))
    previous, line = "", next(lines, "")
    for following in chain(lines, ("",)):
        # WikiText headings are surrounded by blank lines. Table text can also contain "=".
        heading = HEADING.fullmatch(line) if not previous and not following else None
        if heading and heading[1].count("=") == heading[3].count("="):
            depth = heading[1].count("=")
            if depth == 1:
                if title and blocks:
                    yield title, blocks
                title, blocks = heading[2], []
            elif title:
                blocks.append(f"{'#' * min(depth, 6)} {heading[2]}")
        elif title and line:
            blocks.append(line)
        previous, line = line, following
    if title and blocks:
        yield title, blocks


def prepare(parquet, output):
    from pyarrow.parquet import ParquetFile

    if output.exists():
        raise ValueError(f"article directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    batches = ParquetFile(parquet).iter_batches(columns=["text"])
    rows = (text for batch in batches for text in batch.column(0).to_pylist())
    count = 0
    with TemporaryDirectory(dir=output.parent, prefix=".wikitext-") as staging:
        stage = Path(staging)
        for count, (title, blocks) in enumerate(articles(rows), start=1):
            slug = "-".join(re.findall(r"[a-z0-9]+", title.lower()))[:70] or "article"
            article = stage / f"{count:04d}-{slug}.txt"
            article.write_text(f"# {title}\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
        if count == 0:
            raise ValueError("source contains no WikiText article headings")
        stage.rename(output)
    print(f"Prepared {count} WikiText articles in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.parquet, args.output)
    except ImportError:
        parser.error("install PyArrow with python -m pip install pyarrow")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
