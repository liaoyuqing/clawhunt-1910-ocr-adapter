"""AC 1: measured character error rate against the annotated samples."""

from __future__ import annotations

import pytest

from kbocr.adapters.ocr.factory import get_adapter
from kbocr.config import OcrSettings
from kbocr.metrics import aggregate, character_error_rate, levenshtein
from kbocr.samples.render import build_samples

THRESHOLD = 0.10


def test_ground_truth_samples_are_scans_with_metadata():
    pages = build_samples()
    assert len(pages) == 3
    assert all(page.is_scanned for page in pages)
    assert pages[0].has_table_rules, "sample1 must contain a ruled table"
    assert abs(pages[2].rotation_deg) >= 1.0, "sample3 must be photographed at an angle"
    for page in pages:
        assert page.dpi == 200
        assert page.gt_chars > 200
        assert len(page.text_lines) >= 10


def test_levenshtein_matches_known_examples():
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("abc", "abd") == 1
    assert levenshtein("abc", "ab") == 1
    assert levenshtein("abc", "abcd") == 1
    assert levenshtein("", "abc") == 3
    assert levenshtein("kitten", "sitting") == 3


def test_cer_ignores_whitespace_differences_but_reports_them():
    result = character_error_rate("hello world", "helloworld")
    assert result.cer == pytest.approx(0.0)
    assert result.cer_raw > 0.0


def test_two_edits_in_ten_characters_is_twenty_percent():
    result = character_error_rate("abcdefghij", "abcdefghXY")
    assert result.cer == pytest.approx(0.2)
    assert result.edit_distance == 2


def test_perfect_transcription_has_zero_cer():
    text = "1.1 Scope\nThe desk team receives a request."
    assert character_error_rate(text, text).cer == pytest.approx(0.0)


def test_aggregate_is_a_micro_average():
    first = character_error_rate("aaaa", "aaaa", name="a")
    second = character_error_rate("aaaa", "aabb", name="b")
    overall = aggregate([first, second])
    assert overall.ref_chars == 8
    assert overall.edit_distance == 2
    assert overall.cer == pytest.approx(0.25)


def test_sample_cer_stays_within_the_ten_percent_budget():
    """Runs the real adapter on the rendered samples and asserts the budget.

    ``docs/checks/cer-onnx.log`` holds the same run with every number printed;
    this test is the machine-checked assertion behind that log.
    """

    settings = OcrSettings.from_env({"KB_OCR_PROVIDER": "local"})
    adapter = get_adapter(settings=settings)
    results = []
    for page in build_samples():
        lines = adapter.recognize(page.png_bytes())
        hypothesis = "\n".join(line.text for line in lines)
        result = character_error_rate(page.gt_text, hypothesis, name=page.name)
        results.append(result)
        assert result.cer <= THRESHOLD, (
            f"{page.name}: cer={result.cer:.4f} exceeds {THRESHOLD:.2f} "
            f"(edits={result.edit_distance} of {result.ref_chars} chars)"
        )
        # Guard against a recogniser that drops whole paragraphs and still
        # scores well on the characters it did keep.
        expected = len([text for text in page.text_lines if text.strip()])
        assert len(lines) >= 0.8 * expected, (
            f"{page.name}: only {len(lines)} lines for {expected} reference lines"
        )
    overall = aggregate(results)
    assert overall.cer <= THRESHOLD
