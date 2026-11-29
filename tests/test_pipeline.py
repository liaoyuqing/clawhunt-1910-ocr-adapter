"""PDF rendering, paragraph merging and block output."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from kbocr.adapters.ocr.base import OcrLine
from kbocr.config import OcrSettings
from kbocr.pipelines.ocr_ingest import blocks_from_lines, ingest_image, ingest_pdf
from kbocr.pipelines.paragraphs import merge_paragraphs
from kbocr.samples.render import build_samples


@dataclass
class _RecordingAdapter:
    """Adapter double that records the bytes it was handed."""

    lines: list[OcrLine]
    provider: str = "local"
    seen: list[bytes] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.seen = []

    def recognize(self, image_bytes: bytes) -> list[OcrLine]:
        self.seen.append(image_bytes)
        return list(self.lines)


def _line(text: str, y: int, *, x: int = 150, conf: float = 0.95, h: int = 24) -> OcrLine:
    return OcrLine(text=text, bbox=(float(x), float(y), 900.0, float(y + h)), confidence=conf)


def test_lines_within_the_gap_limit_become_one_paragraph():
    lines = [_line("first", 100), _line("second", 130), _line("third", 160)]
    paragraphs = merge_paragraphs(lines)
    assert len(paragraphs) == 1
    assert paragraphs[0].text == "first second third"


def test_large_vertical_gap_starts_a_new_paragraph():
    lines = [_line("first", 100), _line("second", 400)]
    paragraphs = merge_paragraphs(lines)
    assert len(paragraphs) == 2


def test_large_left_indent_starts_a_new_paragraph():
    lines = [_line("body", 100), _line("caption", 130, x=320)]
    paragraphs = merge_paragraphs(lines, x_drift=20.0)
    assert len(paragraphs) == 2


def test_paragraph_bbox_encloses_every_line():
    lines = [_line("a", 100), _line("b", 130)]
    paragraph = merge_paragraphs(lines)[0]
    assert paragraph.bbox == (150.0, 100.0, 900.0, 154.0)


def test_blank_lines_are_ignored():
    lines = [_line("a", 100), _line("   ", 112), _line("b", 124)]
    paragraphs = merge_paragraphs(lines)
    assert len(paragraphs) == 1
    assert paragraphs[0].text == "a b"


def test_ingest_image_passes_bytes_through_and_keeps_the_page():
    png = build_samples()[1].png_bytes()
    adapter = _RecordingAdapter(lines=[_line("hello", 100)])
    blocks = ingest_image(png, adapter, page_no=4, settings=OcrSettings())
    assert adapter.seen == [png]
    assert blocks[0].page_no == 4
    assert blocks[0].to_dict()["meta"]["page_no"] == 4
    assert blocks[0].type == "ocr_text"


def test_block_metadata_records_the_lowest_confidence():
    lines = [_line("good", 100, conf=0.9), _line("bad", 130, conf=0.41)]
    block = blocks_from_lines(lines, settings=OcrSettings())[0]
    assert block.meta["min_confidence"] == pytest.approx(0.41)
    assert block.meta["line_count"] == 2
    assert block.meta["low_confidence"] is True


def test_sample_page_becomes_several_blocks_with_one_page_number():
    from kbocr.adapters.ocr.factory import get_adapter

    page = build_samples()[1]
    adapter = get_adapter(settings=OcrSettings.from_env({"KB_OCR_PROVIDER": "local"}))
    blocks = ingest_image(page.png_bytes(), adapter, page_no=2, settings=OcrSettings())
    assert len(blocks) > 1
    assert {block.page_no for block in blocks} == {2}
    assert all(block.type == "ocr_text" for block in blocks)
    joined = " ".join(block.text for block in blocks)
    assert "1.1" in joined or "2.1" in joined


def test_pdf_rendering_is_200_dpi_and_only_for_needs_ocr_pages():
    pytest.importorskip("pymupdf")
    from kbocr.pipelines.pdf import needs_ocr_pages, render_pdf_page

    page = build_samples()[2]
    pdf_bytes = _make_pdf(page.image)
    flagged = needs_ocr_pages(pdf_bytes)
    assert flagged == [0], "a scan has no text layer and must be flagged"
    rendered = render_pdf_page(pdf_bytes, 0, dpi=200)
    assert rendered.dpi == 200
    assert rendered.page_no == 1
    # A4 at 200 dpi is about 1654 x 2339 px; 72 dpi would be ~595 x 842.
    assert 1600 <= rendered.width_px <= 1700
    assert 2300 <= rendered.height_px <= 2400


def test_pdf_page_with_a_text_layer_is_not_ocr_ed():
    pytest.importorskip("pymupdf")
    from kbocr.pipelines.pdf import needs_ocr_pages

    sentence = (
        "This page already carries a text layer, so the ingestion job reads the "
        "text instead of rasterising the page and running OCR over it. "
        "The paragraph is long enough that the character floor is cleared and "
        "the page is treated as born-digital, not as a scan."
    )
    pdf_bytes = _make_text_pdf(sentence)
    assert needs_ocr_pages(pdf_bytes) == []


def test_mixed_page_with_header_text_and_a_full_page_image_needs_ocr():
    """A scan wrapped in a header line still needs OCR.

    The character floor alone would call this page born-digital: the header
    clears it.  The coverage rule catches it, because the text occupies a
    sliver of the page while the picture occupies most of it.
    """

    pytest.importorskip("pymupdf")
    from kbocr.pipelines.pdf import PdfScanPolicy, needs_ocr_pages, page_needs_ocr

    art = build_samples()[2].image.convert("RGB")
    pdf_bytes = _make_pdf_with_header_and_image(art, "Member space service manual - page 4")
    flagged = needs_ocr_pages(pdf_bytes)
    assert flagged == [0], "text under 2% of the page over a full-page image is a scan"

    doc = _fitz_open(pdf_bytes)
    try:
        relaxed = PdfScanPolicy(image_coverage=1.01, min_chars=1)
        assert page_needs_ocr(doc.load_page(0), relaxed) is False
        assert page_needs_ocr(doc.load_page(0)) is True
    finally:
        doc.close()


def test_page_policy_thresholds_come_from_the_environment():
    from kbocr.pipelines.pdf import PdfScanPolicy

    assert PdfScanPolicy.from_env({}).min_chars == PdfScanPolicy().min_chars
    assert PdfScanPolicy.from_env({"KB_OCR_PDF_MIN_CHARS": "5"}).min_chars == 5
    assert PdfScanPolicy.from_env({"KB_OCR_PDF_IMAGE_COVERAGE": "0.9"}).image_coverage == 0.9


def test_ingest_pdf_uses_the_rendered_page_number():
    pytest.importorskip("pymupdf")

    page = build_samples()[2]
    adapter = _RecordingAdapter(lines=[_line("rendered", 200)])
    blocks = ingest_pdf(_make_pdf(page.image), adapter, settings=OcrSettings())
    assert len(adapter.seen) == 1
    assert blocks[0].page_no == 1
    # The adapter received PNG bytes produced at 200 dpi, not the PDF file.
    assert adapter.seen[0][:8] == b"\x89PNG\r\n\x1a\n"


def _make_pdf(image, *, pages: int = 1) -> bytes:
    """Wrap a rendered sample image into a PDF with no text layer."""

    import io

    page = image.convert("RGB")
    buffer = io.BytesIO()
    page.save(buffer, format="PDF", resolution=200.0)
    return buffer.getvalue()


def _make_text_pdf(text: str, *, wrap: int = 78) -> bytes:
    """Build a one-page PDF that already has a real text layer."""

    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    y = 90.0
    words = text.split()
    line = ""
    for word in words:
        candidate = (line + " " + word).strip()
        if len(candidate) > wrap:
            page.insert_text((72, y), line)
            y += 16.0
            line = word
        else:
            line = candidate
    if line:
        page.insert_text((72, y), line)
    data = doc.tobytes()
    doc.close()
    return data


def _make_pdf_with_header_and_image(image, header: str) -> bytes:
    """A scan plus a one-line text header: the mixed page the policy must catch."""

    import io

    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 40), header)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    page.insert_image(pymupdf.Rect(40, 60, 555, 780), stream=buffer.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def _fitz_open(pdf_bytes: bytes):
    import pymupdf

    return pymupdf.open(stream=pdf_bytes, filetype="pdf")