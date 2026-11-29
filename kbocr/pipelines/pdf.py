"""PDF page rendering for pages that need OCR.

Only pages flagged ``needs_ocr`` are rasterised, and always at the configured
density (200 dpi by default): rendering a scanned page at the naive 72 dpi
produces text a few pixels tall, which no recogniser can recover.
"""

from __future__ import annotations

from dataclasses import dataclass


class PdfUnavailable(RuntimeError):
    """No PDF backend is installed."""


@dataclass(frozen=True)
class RenderedPage:
    """One rasterised page plus the geometry a reviewer may need."""

    page_no: int
    image_bytes: bytes
    dpi: int
    width_px: int
    height_px: int
    rotation: int = 0


def _fitz():
    try:
        import pymupdf  # type: ignore
    except Exception:
        try:
            import fitz as pymupdf  # type: ignore
        except Exception as exc:
            raise PdfUnavailable(
                "PyMuPDF is not installed; install requirements.txt or pass a"
                " page image instead of a PDF"
            ) from exc
    return pymupdf


def needs_ocr_pages(
    pdf_bytes: bytes, *, min_chars_per_page: int = 64
) -> list[int]:
    """Zero-based page indexes whose extracted text is too sparse to trust.

    A page whose text layer holds fewer than ``min_chars_per_page`` characters
    is treated as a scan: an image-only page yields nothing, a real paragraph
    yields hundreds.  This is the only place that decides which pages reach the
    OCR adapter.
    """

    doc = _fitz().open(stream=pdf_bytes, filetype="pdf")
    flagged: list[int] = []
    try:
        for index in range(doc.page_count):
            page = doc.load_page(index)
            text = (page.get_text("text") or "").strip()
            if len(text) < min_chars_per_page:
                flagged.append(index)
    finally:
        doc.close()
    return flagged


def render_pdf_page(pdf_bytes: bytes, page_index: int, *, dpi: int = 200) -> RenderedPage:
    """Rasterise one page to PNG bytes at the requested dpi."""

    fitz = _fitz()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc.load_page(page_index)
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        rotation = int(page.rotation or 0)
        return RenderedPage(
            page_no=page_index + 1,
            image_bytes=pixmap.tobytes("png"),
            dpi=dpi,
            width_px=int(pixmap.width),
            height_px=int(pixmap.height),
            rotation=rotation,
        )
    finally:
        doc.close()
