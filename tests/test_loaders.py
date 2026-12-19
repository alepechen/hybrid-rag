import logging
from pathlib import Path

import pytest

from rag.ingest.loaders import load_documents, normalize


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal PDF with one line of text per page. An empty string gives a blank page.

    Texts must be ASCII without parentheses or backslashes.
    """
    page_ids = [4 + 2 * i for i in range(len(page_texts))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_texts)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, text in zip(page_ids, page_texts, strict=True):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref_at = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    pdf += f"startxref\n{xref_at}\n%%EOF\n".encode()
    return pdf


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\x00b", "ab"),
        ("a\n\n\n\n\nb", "a\n\nb"),
        ("a\n\nb", "a\n\nb"),
        ("a   \nb\t\nc  ", "a\nb\nc"),
        ("a\n  \n \t \n\nb", "a\n\nb"),
        ("a\r\n\r\n\r\n\r\nb\rc", "a\n\nb\nc"),
        ("    indented code", "    indented code"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_markdown_keeps_headers_and_is_normalized(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(
        b"\xef\xbb\xbf# Title  \r\n\r\n\r\n\r\n## Sub\r\ncaf\xc3\xa9\x00"
    )

    result = load_documents(tmp_path)

    [document] = result.documents
    assert document.source == "a.md"
    assert document.text == "# Title\n\n## Sub\ncafé"
    assert document.pages is None
    assert result.skipped == []


def test_pdf_gives_one_string_per_page(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_bytes(make_pdf(["First page", "", "Third page"]))

    [document] = load_documents(tmp_path).documents

    assert document.pages == ["First page", "", "Third page"]
    assert document.text == "First page\n\nThird page"


def test_pdf_without_text_is_skipped_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "scan.pdf").write_bytes(make_pdf(["", ""]))

    result = load_documents(tmp_path)

    assert result.documents == []
    assert result.skipped == ["scan.pdf"]
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "scan.pdf: no extractable text" in record.getMessage()


def test_other_file_types_are_skipped_and_each_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    for name in ["notes.txt", "page.html", "README"]:
        (tmp_path / name).write_text("text")

    result = load_documents(tmp_path)

    assert result.documents == []
    assert result.skipped == ["README", "notes.txt", "page.html"]
    assert [record.args[0] for record in caplog.records] == result.skipped


@pytest.mark.parametrize(("name", "content"), [("bad.pdf", b"not a pdf"), ("bad.md", b"\xff\xfe!")])
def test_unreadable_file_does_not_stop_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, name: str, content: bytes
) -> None:
    (tmp_path / name).write_bytes(content)
    (tmp_path / "good.md").write_text("# Good")

    result = load_documents(tmp_path)

    assert [document.source for document in result.documents] == ["good.md"]
    assert result.skipped == [name]
    assert f"{name}: could not read it" in caplog.text


def test_subfolders_sorted_order_and_uppercase_suffix(tmp_path: Path) -> None:
    (tmp_path / "guide").mkdir()
    (tmp_path / "guide" / "config.md").write_text("nested")
    (tmp_path / "b.MD").write_text("b")
    (tmp_path / "a.md").write_text("a")

    sources = [document.source for document in load_documents(tmp_path).documents]

    assert sources == ["a.md", "b.MD", "guide/config.md"]


def test_symlinks_outside_the_docs_dir_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    docs, outside = tmp_path / "docs", tmp_path / "outside"
    docs.mkdir()
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    (docs / "real.md").write_text("real")
    (docs / "leak.md").symlink_to(outside / "secret.md")
    (docs / "alias.md").symlink_to(docs / "real.md")  # inside docs_dir, so allowed

    with caplog.at_level(logging.WARNING):
        result = load_documents(docs)

    assert [document.source for document in result.documents] == ["alias.md", "real.md"]
    assert result.skipped == ["leak.md"]
    assert "leak.md: it links to a file outside" in caplog.text


def test_missing_docs_dir_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="docs directory not found"):
        load_documents(tmp_path / "nope")
