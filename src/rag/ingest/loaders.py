"""Markdown and PDF loaders."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from rag.models import Document

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """The loaded documents, plus the source names of the files that were skipped."""

    documents: list[Document]
    skipped: list[str]


def normalize(text: str) -> str:
    """Clean up raw text from any loader.

    Removes null characters and trailing whitespace on each line, and collapses runs of
    3+ newlines to a single blank line. Line endings become `\\n`.
    """
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip line ends first, so lines holding only spaces count towards a newline run.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text)


def load_markdown(path: Path, source: str) -> Document:
    """Read a UTF-8 Markdown file, keeping its `#` headers."""
    # `utf-8-sig` drops a byte-order mark, which would otherwise hide a first-line header.
    text = path.read_text(encoding="utf-8-sig")
    return Document(source=source, text=normalize(text), pages=None)


def load_pdf(path: Path, source: str) -> Document | None:
    """Extract a PDF's text page by page. Returns `None` if no page has any text.

    `pages[0]` is page 1. Empty pages are kept so that later page numbers stay correct.
    """
    pages = [normalize(page.extract_text() or "") for page in PdfReader(path).pages]
    if not any(page.strip() for page in pages):
        return None
    return Document(source=source, text=normalize("\n\n".join(pages)), pages=pages)


def load_documents(docs_dir: Path) -> LoadResult:
    """Load every `.md` and `.pdf` file under `docs_dir`, including subfolders.

    Each document's `source` is its path relative to `docs_dir`. Files are visited in
    sorted order, so repeated runs give the same result. Files of other types, PDFs
    without text, files that cannot be read and symlinks that point outside `docs_dir`
    are logged and listed as skipped.
    """
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"docs directory not found: {docs_dir}")

    root = docs_dir.resolve()
    result = LoadResult(documents=[], skipped=[])
    files = sorted(
        (path.relative_to(docs_dir).as_posix(), path)
        for path in docs_dir.rglob("*")
        if path.is_file()
    )
    for source, path in files:
        # Indexed text is shown to users, so never read a file from elsewhere on disk.
        if not path.resolve().is_relative_to(root):
            logger.warning("Skipping %s: it links to a file outside %s", source, docs_dir)
            result.skipped.append(source)
            continue
        suffix = path.suffix.lower()
        if suffix not in (".md", ".pdf"):
            logger.info("Skipping %s: unsupported file type", source)
            result.skipped.append(source)
            continue
        try:
            loader = load_markdown if suffix == ".md" else load_pdf
            document = loader(path, source)
        # pypdf raises many exception types on damaged files; one bad file must not stop the run.
        except Exception as error:
            logger.warning("Skipping %s: could not read it (%s)", source, error)
            result.skipped.append(source)
            continue
        if document is None:
            logger.warning("Skipping %s: no extractable text", source)
            result.skipped.append(source)
            continue
        result.documents.append(document)
    return result
