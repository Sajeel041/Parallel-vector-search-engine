"""Split documents into bounded passages while retaining section boundaries."""

import re


HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")


def sections(text):
    headings = []
    paragraphs = []
    current = []

    for line in text.splitlines():
        line = line.strip()
        heading = HEADING.fullmatch(line)
        if heading or not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            if heading:
                if paragraphs:
                    yield " / ".join(name for _, name in headings) or "Introduction", paragraphs
                    paragraphs = []
                level = len(heading[1])
                headings = [(depth, name) for depth, name in headings if depth < level]
                headings.append((level, heading[2]))
        else:
            current.append(line)

    if current:
        paragraphs.append(" ".join(current))
    if paragraphs:
        yield " / ".join(name for _, name in headings) or "Introduction", paragraphs


def paragraph_units(paragraph, max_words):
    paragraph = " ".join(paragraph.split())
    if len(paragraph.split()) <= max_words:
        yield paragraph
        return

    for sentence in SENTENCE_BREAK.split(paragraph):
        words = sentence.split()
        if len(words) <= max_words:
            yield sentence
            continue
        # Divide an exceptionally long sentence into balanced word ranges.
        parts = (len(words) + max_words - 1) // max_words
        for part in range(parts):
            start = part * len(words) // parts
            end = (part + 1) * len(words) // parts
            yield " ".join(words[start:end])


def passages(text, max_words, overlap_words):
    for section, paragraphs in sections(text):
        current = []
        length = 0
        for paragraph in paragraphs:
            for unit in paragraph_units(paragraph, max_words):
                words = len(unit.split())
                if current and length + words > max_words:
                    body = " ".join(current)
                    yield section, body
                    # Repeat only a complete trailing sentence when it fits.
                    tail = SENTENCE_BREAK.split(body)[-1]
                    length = len(tail.split())
                    if length <= min(overlap_words, max_words - words):
                        current = [tail]
                    else:
                        current = []
                        length = 0
                current.append(unit)
                length += words
        if current:
            yield section, " ".join(current)
