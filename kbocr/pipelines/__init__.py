"""Ingestion pipelines that turn documents into knowledge-base blocks."""

from .ocr_ingest import (
    OcrBlock,
    ingest_image,
    ingest_pdf,
    merge_paragraphs,
    render_pdf_page,
)

__all__ = [
    "OcrBlock",
    "ingest_image",
    "ingest_pdf",
    "merge_paragraphs",
    "render_pdf_page",
]
