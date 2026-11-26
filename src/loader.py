"""Step 1a: read a .txt or .pdf file into plain text."""

from pypdf import PdfReader


def load_pages(path: str) -> list[str]:
    """Returns one text string per page. A .txt file counts as a single page."""
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return [page.extract_text() or "" for page in reader.pages]
    with open(path, "r", encoding="utf-8") as f:
        return [f.read()]


def load_document(path: str) -> str:
    """Whole document as one string (same behaviour as before)."""
    return "\n".join(load_pages(path))
