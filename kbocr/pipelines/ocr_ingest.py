"""Turn a document into ``ocr_text`` blocks that keep their page number.

The blocks are what the indexing job consumes.  They are deliberately the
only output of this module: OCR text is used for retrieval only and is never
served as an answer, so nothing here writes a user-visible document body.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..adapters.ocr.base import OcrAdapter, OcrLine
from ..config import OcrSettings
from .paragraphs import Paragraph, merge_paragraphs
from .pdf import needs_ocr_pages, render_pdf_page

BLOCK_TYPE = "ocr_text"


@dataclass
class OcrBlock:
    """One ``ocr_text`` block: a paragraph plus the review metadata."""

    type: str
    text: str
    page_no: int
    bbox: tuple[float, float, float, float]
    confidence: float
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "text": self.text,
            "page_no": self.page_no,
            "bbox": [float(v) for v in self.bbox],
            "meta": dict(self.meta),
        }


def _block_from_paragraph(paragraph: Paragraph, min_conf: float) -> OcrBlock:
    low_lines = paragraph.low_confidence_lines(min_conf)
    return OcrBlock(
        type=BLOCK_TYPE,
        text=paragraph.text,
        page_no=paragraph.page_no,
        bbox=paragraph.bbox,
        confidence=round(paragraph.confidence, 4),
        meta={
            "page_no": paragraph.page_no,
            "low_confidence": bool(low_lines),
            "line_count": len(paragraph.lines),
            "low_confidence_line_count": len(low_lines),
            "min_confidence": round(
                min(
                    (ln.confidence if ln.confidence is not None else 0.0)
                    for ln in paragraph.lines
                ),
                4,
            ),
            "lines": [
                {
                    **line.to_dict(),
                    "low_confidence": line.is_low_confidence(min_conf),
                }
                for line in paragraph.lines
            ],
        },
    )


def blocks_from_lines(
    lines: list[OcrLine],
    *,
    page_no: int = 1,
    settings: OcrSettings | None = None,
) -> list[OcrBlock]:
    """Merge lines into paragraphs and wrap each one as a block."""

    cfg = settings or OcrSettings.from_env()
    paragraphs = merge_paragraphs(lines, page_no=page_no)
    return [_block_from_paragraph(p, cfg.min_conf) for p in paragraphs]


def ingest_image(
    image_bytes: bytes,
    adapter: OcrAdapter,
    *,
    page_no: int = 1,
    settings: OcrSettings | None = None,
) -> list[OcrBlock]:
    """Recognise one page image (png/jpg) and return its blocks."""

    lines = adapter.recognize(image_bytes)
    return blocks_from_lines(lines, page_no=page_no, settings=settings)


def ingest_pdf(
    pdf_bytes: bytes,
    adapter: OcrAdapter,
    *,
    settings: OcrSettings | None = None,
    max_pages: int | None = None,
) -> list[OcrBlock]:
    """OCR every ``needs_ocr`` page of a PDF, at the configured dpi."""

    cfg = settings or OcrSettings.from_env()
    pages = needs_ocr_pages(pdf_bytes)
    if max_pages is not None:
        pages = pages[:max_pages]
    blocks: list[OcrBlock] = []
    for index in pages:
        rendered = render_pdf_page(pdf_bytes, index, dpi=cfg.dpi)
        lines = adapter.recognize(rendered.image_bytes)
        blocks.extend(
            blocks_from_lines(lines, page_no=rendered.page_no, settings=cfg)
        )
    return blocks