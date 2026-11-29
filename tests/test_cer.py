"""AC 1: measured character error rate against the committed samples."""

from __future__ import annotations

import pytest

from kbocr.adapters.ocr.factory import get_adapter
from kbocr.config import OcrSettings
from kbocr.metrics import aggregate, character_error_rate, levenshtein
from kbocr.samples.dataset import load_samples
from kbocr.samples.render import build_samples

THRESHOLD = 0.10


def test_samples_are_committed_files_with_transcripts():
    """The CER number must come from files a reviewer can open, not a render."""

    samples = load_samples()
    assert len(samples) == 5
    for sample in samples:
        assert sample.image_path.is_file()
        assert sample.image_path.stat().st_size > 100_000, "a real page is not tiny"
        assert sample.image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(sample.text_lines) >= 10
        assert sample.dpi == 200
        assert sample.is_scanned


def test_sample_pages_are_scans_with_the_expected_artefacts():
    pages = build_samples()
    assert pages[0].has_table_rules, "sample1 must contain a ruled table"
    assert abs(pages[2].rotation_deg) >= 1.0, "sample3 must be photographed at an angle"
    assert pages[3].degrade == "stress", "sample4 must be the degraded copy"
    assert pages[4].degrade == "stress" and pages[4].contrast < 1.0, (
        "sample5 must be the low-contrast, small-type page"
    )
    for page in pages:
        assert page.gt_chars > 200


def test_committed_pngs_match_a_fresh_render():
    """Rendering is deterministic, so the committed bytes are reproducible."""

    rendered = {page.name: page.png_bytes() for page in build_samples()}
    for sample in load_samples():
        assert rendered[sample.name] == sample.image_bytes, (
            f"{sample.name}.png differs from a fresh render; regenerate with"
            " python scripts/make_samples.py samples"
        )


def test_committed_transcripts_match_the_rendered_lines():
    """The .gt.txt on disk is the transcript the renderer produced.

    Blank lines are not part of a transcript - they carry no characters - so
    both sides drop them before comparing.
    """

    rendered = {
        page.name: [line for line in page.text_lines if line.strip()]
        for page in build_samples()
    }
    for sample in load_samples():
        assert sample.text_lines == rendered[sample.name]


def _sharpness(img) -> float:
    """Mean absolute Laplacian: high for crisp text, low for a softened scan."""

    import numpy as np

    arr = np.asarray(img.convert("L"), dtype=np.float32)
    lap = (
        -4 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )
    return float(np.abs(lap).mean())


def test_samples_carry_scan_artefacts_not_clean_renders():
    """The pages must be damaged, or a CER of 0.2% would prove nothing.

    A crisp render of a font would let any recogniser score near zero, so the
    renderer softens the page, loses resolution and adds lossy blocking.  This
    test pins that: the committed pages must be measurably softer than a clean
    render of the same text, and must carry visible sensor noise.
    """

    import numpy as np
    from PIL import Image

    from kbocr.samples.render import BODY_SIZE, LINE_HEIGHT, TOP

    undamaged = {page.name: page for page in build_samples(degrade_override="none")}
    committed = {sample.name: sample for sample in load_samples()}
    band = (TOP - 40, TOP + 14 * LINE_HEIGHT + 40)

    for name, sample in committed.items():
        page = Image.open(sample.image_path).convert("L")
        clean = undamaged[name].image.convert("L")
        damaged_edges = _sharpness(page.crop((0, band[0], page.width, band[1])))
        clean_edges = _sharpness(clean.crop((0, band[0], clean.width, band[1])))
        assert damaged_edges < 0.8 * clean_edges, (
            f"{name}: edge energy {damaged_edges:.2f} is not softened from the"
            f" clean render ({clean_edges:.2f}); the page is not a scan"
        )
        noise = float(np.asarray(page, dtype=np.float32)[:200, :200].std())
        assert noise > 1.0, f"{name} has no sensor noise"

    # The damage must show in the palette too: a crisp render of dark ink on
    # light paper is nearly two-valued, a scan is not.
    page = np.asarray(Image.open(committed["sample1"].image_path).convert("L"))
    midtones = float(((page > 60) & (page < 210)).mean())
    assert midtones > 0.02, f"only {midtones:.3%} midtones: the page is still crisp"


def test_cer_rises_with_the_damage_on_the_same_content():
    """sample1 and sample5 share text; only size, contrast and damage differ.

    Pinning the direction - not the exact numbers - proves the CER figure is
    measuring the page and not a constant: the degraded copy of the same
    words must score worse, while both stay inside the budget.  If a future
    change made the samples cleaner, this test fails before the headline
    number quietly becomes meaningless.
    """

    adapter = get_adapter(settings=OcrSettings.from_env({"KB_OCR_PROVIDER": "local"}))
    scores = {}
    for sample in load_samples():
        lines = adapter.recognize(sample.image_bytes)
        hypothesis = "\n".join(line.text for line in lines)
        scores[sample.name] = character_error_rate(
            sample.ground_truth, hypothesis, name=sample.name
        ).cer

    assert scores["sample5"] > scores["sample1"], (
        f"the degraded copy scored {scores['sample5']:.4f}, the clean one"
        f" {scores['sample1']:.4f}; the hard setting is not actually harsher"
    )
    assert scores["sample5"] <= THRESHOLD
    assert scores["sample1"] <= THRESHOLD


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


def test_committed_samples_stay_within_the_ten_percent_budget():
    """Runs the real adapter over the committed PNGs and asserts the budget.

    ``docs/checks/cer-onnx.log`` holds the same run with every number printed;
    this test is the machine-checked assertion behind that log.
    """

    settings = OcrSettings.from_env({"KB_OCR_PROVIDER": "local"})
    adapter = get_adapter(settings=settings)
    results = []
    for sample in load_samples():
        lines = adapter.recognize(sample.image_bytes)
        hypothesis = "\n".join(line.text for line in lines)
        result = character_error_rate(sample.ground_truth, hypothesis, name=sample.name)
        results.append(result)
        assert result.cer <= THRESHOLD, (
            f"{sample.name}: cer={result.cer:.4f} exceeds {THRESHOLD:.2f} "
            f"(edits={result.edit_distance} of {result.ref_chars} chars)"
        )
        # Guard against a recogniser that drops whole paragraphs and still
        # scores well on the characters it did keep.
        expected = len(sample.text_lines)
        assert len(lines) >= 0.7 * expected, (
            f"{sample.name}: only {len(lines)} lines for {expected} reference lines"
        )
    overall = aggregate(results)
    assert overall.cer <= THRESHOLD