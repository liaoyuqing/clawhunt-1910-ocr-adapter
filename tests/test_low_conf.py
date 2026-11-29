"""AC 2: lines below KB_OCR_MIN_CONF are flagged for review."""

from __future__ import annotations

import pytest

from kbocr.adapters.ocr.base import OcrLine
from kbocr.config import OcrSettings
from kbocr.pipelines.ocr_ingest import blocks_from_lines


def _page(confidences: list[float | None]):
    return [
        OcrLine(
            text=f"row {index}",
            bbox=(150.0, 100.0 + index * 30, 900.0, 124.0 + index * 30),
            confidence=confidence,
        )
        for index, confidence in enumerate(confidences)
    ]


def test_three_low_and_five_normal_lines_flag_exactly_three():
    confidences = [0.31, 0.55, 0.59, 0.85, 0.90, 0.93, 0.88, 0.97]
    blocks = blocks_from_lines(_page(confidences), settings=OcrSettings())
    assert len(blocks) == 1
    block = blocks[0]
    assert block.meta["low_confidence"] is True
    assert block.meta["low_confidence_line_count"] == 3
    flagged = [line for line in block.meta["lines"] if line["confidence"] < 0.6]
    assert len(flagged) == 3
    assert [line["confidence"] for line in flagged] == pytest.approx([0.31, 0.55, 0.59])


def test_threshold_from_config_changes_the_flag_count():
    confidences = [0.31, 0.55, 0.59, 0.85, 0.90, 0.93, 0.88, 0.97]
    strict = OcrSettings.from_env({"KB_OCR_MIN_CONF": "0.9"})
    blocks = blocks_from_lines(_page(confidences), settings=strict)
    # Strictly below 0.9: 0.31, 0.55, 0.59, 0.85, 0.88 - the 0.90 line passes.
    assert blocks[0].meta["low_confidence_line_count"] == 5


def test_all_confident_page_is_not_flagged():
    blocks = blocks_from_lines(_page([0.91, 0.95, 0.99]), settings=OcrSettings())
    assert blocks[0].meta["low_confidence"] is False
    assert blocks[0].meta["low_confidence_line_count"] == 0


def test_value_exactly_at_the_threshold_is_accepted():
    line = OcrLine(text="edge", bbox=(0, 0, 10, 10), confidence=0.6)
    assert line.is_low_confidence(0.6) is False
    below = OcrLine(text="edge", bbox=(0, 0, 10, 10), confidence=0.5999)
    assert below.is_low_confidence(0.6) is True


def test_missing_confidence_counts_as_low_confidence():
    line = OcrLine(text="unknown", bbox=(0, 0, 10, 10), confidence=None)
    assert line.is_low_confidence(0.6) is True
    blocks = blocks_from_lines([line], settings=OcrSettings())
    assert blocks[0].meta["low_confidence"] is True
    assert blocks[0].meta["low_confidence_line_count"] == 1


def test_mixed_block_flags_the_block_but_only_the_bad_lines():
    blocks = blocks_from_lines(_page([0.95, 0.42, 0.97]), settings=OcrSettings())
    block = blocks[0]
    assert block.meta["low_confidence"] is True
    assert block.meta["low_confidence_line_count"] == 1
    assert block.meta["lines"][1]["confidence"] == pytest.approx(0.42)
    assert block.meta["lines"][0]["confidence"] == pytest.approx(0.95)


def test_block_flag_is_any_not_mean():
    """One bad line in a long clean block must still raise the flag."""

    confidences = [0.97] * 20 + [0.30]
    blocks = blocks_from_lines(_page(confidences), settings=OcrSettings())
    assert blocks[0].confidence > 0.9
    assert blocks[0].meta["low_confidence"] is True


def test_separate_paragraphs_get_separate_blocks():
    lines = [
        OcrLine(text="first", bbox=(150, 100, 800, 124), confidence=0.95),
        OcrLine(text="second", bbox=(150, 130, 800, 154), confidence=0.40),
        OcrLine(text="far", bbox=(150, 400, 800, 424), confidence=0.99),
    ]
    blocks = blocks_from_lines(lines, settings=OcrSettings())
    assert len(blocks) == 2
    assert blocks[0].meta["low_confidence_line_count"] == 1
    assert blocks[1].meta["low_confidence"] is False


def test_threshold_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("KB_OCR_MIN_CONF", "0.8")
    blocks = blocks_from_lines(_page([0.75, 0.85]), settings=None)
    assert blocks[0].meta["low_confidence_line_count"] == 1


def test_every_line_in_the_block_carries_its_own_flag():
    """The document detail page highlights individual lines, not whole blocks."""

    blocks = blocks_from_lines(_page([0.95, 0.42, 0.77, 0.30]), settings=OcrSettings())
    lines = blocks[0].meta["lines"]
    assert [line["low_confidence"] for line in lines] == [False, True, False, True]
    assert lines[1]["confidence"] == pytest.approx(0.42)
    assert lines[3]["confidence"] == pytest.approx(0.30)


def test_block_keeps_page_number_and_block_type():
    blocks = blocks_from_lines(_page([0.99]), page_no=7, settings=OcrSettings())
    payload = blocks[0].to_dict()
    assert payload["type"] == "ocr_text"
    assert payload["page_no"] == 7
    assert payload["meta"]["page_no"] == 7