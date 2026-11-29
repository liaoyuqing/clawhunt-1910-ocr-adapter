"""The adapter contract itself: what a line must look like."""

from __future__ import annotations

import pytest

from kbocr.adapters.ocr.base import OcrAdapter, OcrLine
from kbocr.adapters.ocr.cloud import CloudOcrAdapter
from kbocr.adapters.ocr.local import LocalOcrAdapter


def test_line_keeps_text_bbox_and_confidence():
    line = OcrLine(text="hello", bbox=(10.0, 20.0, 110.0, 44.0), confidence=0.93)
    assert line.text == "hello"
    assert line.bbox == (10.0, 20.0, 110.0, 44.0)
    assert line.confidence == pytest.approx(0.93)
    assert line.width == pytest.approx(100.0)
    assert line.height == pytest.approx(24.0)


def test_bbox_must_have_four_ordered_values():
    with pytest.raises(ValueError, match="four values"):
        OcrLine(text="x", bbox=(0.0, 0.0, 10.0), confidence=0.9)
    with pytest.raises(ValueError, match="ordered"):
        OcrLine(text="x", bbox=(10.0, 0.0, 0.0, 10.0), confidence=0.9)


def test_line_serialises_to_plain_types():
    payload = OcrLine(text="a", bbox=(1, 2, 3, 4), confidence=0.9123456).to_dict()
    assert payload["bbox"] == [1.0, 2.0, 3.0, 4.0]
    assert payload["confidence"] == pytest.approx(0.9123)


def test_adapters_satisfy_the_protocol():
    assert isinstance(LocalOcrAdapter(), OcrAdapter)
    assert isinstance(CloudOcrAdapter(), OcrAdapter)
    assert LocalOcrAdapter.provider == "local"
    assert CloudOcrAdapter.provider == "cloud"


def test_empty_payload_is_rejected_not_silently_accepted():
    from kbocr.ocr_engine.imaging import ImageDecodeError

    with pytest.raises(ImageDecodeError):
        LocalOcrAdapter().recognize(b"")
