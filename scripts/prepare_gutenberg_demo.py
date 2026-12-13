"""Download and prepare five historical documents for the text-search demo."""

import argparse
import re
from pathlib import Path
from urllib.request import urlopen


DOCUMENTS = (
    (1, "01 Declaration of Independence.txt", "IN CONGRESS, July 4, 1776"),
    (2, "02 Bill of Rights.txt", "The United States Bill of Rights."),
    (4, "03 Gettysburg Address.txt", "Four score and seven years ago"),
    (5, "04 United States Constitution.txt", "We the people of the United States"),
    (8, "05 Lincoln's Second Inaugural Address.txt", "Fellow countrymen:"),
)


def prepare_documents(output):
    originals = output / "gutenberg-originals"
    corpus = output / "gutenberg-documents"
    originals.mkdir(parents=True, exist_ok=True)
    corpus.mkdir(parents=True, exist_ok=True)

    for book_id, name, opening in DOCUMENTS:
        original = originals / f"pg{book_id}.txt"
        if original.exists():
            raw = original.read_bytes()
        else:
            url = f"https://gutenberg.pglaf.org/cache/epub/{book_id}/pg{book_id}.txt"
            with urlopen(url, timeout=30) as response:
                raw = response.read()

        text = raw.decode("utf-8-sig")
        start = re.search(r"^" + re.escape(opening), text, re.MULTILINE)
        end = re.search(r"^\*\*\* END OF THE PROJECT GUTENBERG EBOOK", text, re.MULTILINE)
        if start is None or end is None or start.end() >= end.start():
            raise ValueError(f"could not locate the document body in pg{book_id}.txt")
        body = text[start.start():end.start()].strip() + "\n"
        body = body.replace("\r\n", "\n")

        path = corpus / name
        if path.exists() and path.read_text(encoding="utf-8") != body:
            raise ValueError(f"prepared file already exists with different text: {path}")
        if not original.exists():
            with original.open("xb") as destination:
                destination.write(raw)
        if not path.exists():
            with path.open("x", encoding="utf-8") as destination:
                destination.write(body)
    print(f"Prepared {len(DOCUMENTS)} documents in {corpus}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("datasets/generated"))
    args = parser.parse_args()
    try:
        prepare_documents(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
