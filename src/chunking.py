"""Step 1b: split long text into chunks.

Two chunkers live here so you can compare them with the evaluation script:

  chunk_text_fixed()  the original v1 method: cut every N characters
                      (can cut words and sentences in half)
  chunk_text()        the v2 method: split at sentence / list-item / paragraph
                      boundaries, then pack whole sentences into chunks of
                      about N characters
"""

import re

from src.config import CHUNK_SIZE, CHUNK_OVERLAP

# A "unit" ends after . ! or ? (followed by whitespace), at a blank line,
# or right before a list item such as "- item", "1. item" or "• item".
# The (?<=[^\d\s][.!?]) part means "not right after a number", so the "1." of
# a numbered list stays attached to its text instead of being cut off.
_UNIT_BREAK = re.compile(r"(?<=[^\d\s][.!?])\s+|\n\s*\n|\n(?=\s*(?:[-•*]|\d+[.)])\s)")


def chunk_text_fixed(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """Original v1 chunker: fixed-size character windows with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def _split_long(unit: str, size: int) -> list[str]:
    """Split one very long sentence at word boundaries so it fits in a chunk."""
    pieces, current = [], ""
    for word in unit.split():
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def _text_length(units: list[str]) -> int:
    """Length of the units once joined with single spaces."""
    return sum(len(u) for u in units) + max(len(units) - 1, 0)


def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """v2 chunker: never cuts inside a sentence (unless one sentence is
    longer than chunk_size). Line breaks inside a sentence become spaces,
    which also cleans up PDF text that was wrapped at the page margin."""
    # 1. Break the text into small units (sentences, list items, ...)
    units = []
    for part in _UNIT_BREAK.split(text):
        part = re.sub(r"\s+", " ", part).strip()
        if not part:
            continue
        units.extend(_split_long(part, chunk_size) if len(part) > chunk_size else [part])

    # 2. Pack units into chunks of at most chunk_size characters
    chunks, current = [], []
    for unit in units:
        if current and _text_length(current) + 1 + len(unit) > chunk_size:
            chunks.append(" ".join(current))
            # carry the last unit(s) into the next chunk as overlap
            carry = []
            for prev in reversed(current):
                if _text_length([prev] + carry) > overlap:
                    break
                carry.insert(0, prev)
            current = carry
            if current and _text_length(current) + 1 + len(unit) > chunk_size:
                current = []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks

def chunk_pages(pages: list[str], chunker=chunk_text, chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP, paged=True) -> list[dict]:
    """Chunk each page separately, so every chunk remembers its page number
    and never runs across a page break (which would drag the page header or
    footer into the middle of a sentence).

    Returns a list like: {'id': 7, 'page': 3, 'text': '...'}
    For a .txt file (paged=False) the page is None."""
    chunks = []
    for page_number, page_text in enumerate(pages, start=1):
        for text in chunker(page_text, chunk_size, overlap):
            chunks.append({
                "id": len(chunks) + 1,
                "page": page_number if paged else None,
                "text": text,
            })
    return chunks

def chunk_document(pages: list[str], chunker=chunk_text, chunk_size=CHUNK_SIZE,
                   overlap=CHUNK_OVERLAP, paged=True) -> list[dict]:
    """Best of both: chunk the WHOLE document (exactly the chunks your exam
    measured), then work out which page(s) each chunk came from.

    How: both chunkers produce text whose words appear in the same order as in
    the document, separated by single spaces. So each chunk can be found inside
    a whitespace-cleaned copy of the full text, and its position tells us the page.

    Returns dicts like {'id': 7, 'page': 3, 'end_page': 4, 'text': '...'}.
    'end_page' differs from 'page' when a chunk runs across a page break."""
    # 1. Clean each page the same way, and remember where each page starts
    page_starts, cleaned = [], []
    position = 0
    for page_text in pages:
        clean = " ".join(page_text.split())
        page_starts.append(position)
        cleaned.append(clean)
        position += len(clean) + (1 if clean else 0)   # +1 for the joining space
    full = " ".join(c for c in cleaned if c)

    def page_at(offset: int) -> int:
        number = 1
        for i, start in enumerate(page_starts, start=1):
            if cleaned[i - 1] and start <= offset:
                number = i
        return number

    # 2. Chunk the whole document and locate every chunk in the cleaned text
    chunks, search_from = [], 0
    for text in chunker("\n".join(pages), chunk_size, overlap):
        clean_chunk = " ".join(text.split())
        start = full.find(clean_chunk, search_from)
        if start == -1:                       # should not happen; fall back to searching everywhere
            start = full.find(clean_chunk)
        if start == -1 or not paged:
            page = end_page = None
        else:
            page = page_at(start)
            end_page = page_at(start + len(clean_chunk) - 1)
            search_from = start + 1           # overlapping chunks start a little later
        chunks.append({"id": len(chunks) + 1, "page": page, "end_page": end_page, "text": text})
    return chunks