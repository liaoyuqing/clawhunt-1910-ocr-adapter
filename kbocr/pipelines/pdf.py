"""Decide which PDF pages need OCR and rasterise them at the right density.

A page needs OCR when its text layer cannot carry the document: either the
layer is essentially empty (a pure scan), or the page is mostly a picture and
the handful of characters are a stamp or a page number.  Both rules are
thresholds, so they live in :class:`PdfScanPolicy` and can be overridden per
call or from the environment instead of being buried in the parser.

Only pages that need OCR are rasterised, and always at the configured density
(200 dpi by default): rendering a scanned page at the naive 72 dpi produces
text a few pixels tall, which no recogniser can recover.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


class PdfUnavailable(RuntimeError):
    """No PDF backend is installed."""


@dataclass(frozen=True)
class PdfScanPolicy:
    """Thresholds deciding whether a page's text layer can be trusted.

    ``min_chars`` is the absolute floor: fewer extractable characters than
    this and the page is a scan, whatever it also contains.  The coverage
    pair is the relative rule for mixed pages: when images occupy more than
    ``image_coverage`` of the page and the text covers less than
    ``text_coverage`` of it, the text is decoration around a picture - a
    header line above a full-page scan - and the page still needs OCR.

    Both rules are deliberately generous: a page wrongly sent to OCR costs one
    recognition pass, while a scan wrongly trusted loses its whole content.
    """

    min_chars: int = 32
    image_coverage: float = 0.5
    text_coverage: float = 0.02

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "PdfScanPolicy":
        source = os.environ if env is None else env
        raw_chars = (source.get("KB_OCR_PDF_MIN_CHARS") or "").strip()
        raw_image = (source.get("KB_OCR_PDF_IMAGE_COVERAGE") or "").strip()
        return cls(
            min_chars=int(raw_chars) if raw_chars else cls.min_chars,
            image_coverage=(
                float(raw_image) if raw_image else cls.image_coverage
            ),
        )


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


def _coverage(page) -> tuple[float, float]:
    """(image area, text area) as fractions of the page rectangle."""

    rect = page.rect
    area = float(rect.width * rect.height) or 1.0
    image_area = 0.0
    for info in page.get_image_info() or []:
        bbox = info.get("bbox")
        if not bbox:
            continue
        width = max(0.0, float(bbox[2]) - float(bbox[0]))
        height = max(0.0, float(bbox[3]) - float(bbox[1]))
        image_area += width * height
    text_area = 0.0
    for block in page.get_text("blocks") or []:
        if len(block) < 5:
            continue
        x0, y0, x1, y1 = (float(v) for v in block[:4])
        text_area += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return min(1.0, image_area / area), min(1.0, text_area / area)


def page_needs_ocr(page, policy: PdfScanPolicy | None = None) -> bool:
    """True when this page's text layer cannot be trusted on its own."""

    rule = policy or PdfScanPolicy()
    text = (page.get_text("text") or "").strip()
    if len(text) < rule.min_chars:
        return True
    image_coverage, text_coverage = _coverage(page)
    return (
        image_coverage > rule.image_coverage and text_coverage < rule.text_coverage
    )


def needs_ocr_pages(
    pdf_bytes: bytes, *, policy: PdfScanPolicy | None = None
) -> list[int]:
    """Zero-based indexes of the pages that must go through the adapter."""

    rule = policy or PdfScanPolicy.from_env()
    doc = _fitz().open(stream=pdf_bytes, filetype="pdf")
    flagged: list[int] = []
    try:
        for index in range(doc.page_count):
            if page_needs_ocr(doc.load_page(index), rule):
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
