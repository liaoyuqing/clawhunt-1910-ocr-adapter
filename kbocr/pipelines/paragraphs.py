"""Merge recognised lines into paragraphs, keeping every line for review.

Two lines belong to the same paragraph when the vertical gap between them is
at most ``LINE_GAP_RATIO`` of the line height *and* their left edges are
within ``X_DRIFT`` pixels.  Both conditions matter: a centred caption right
under a paragraph has a small gap but a very different left edge, and an
indented list item has a small left drift but a large gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..adapters.ocr.base import OcrLine

LINE_GAP_RATIO = 0.75
X_DRIFT = 20.0


@dataclass
class Paragraph:
    """A run of lines that belong together, with its page rectangle."""

    lines: list[OcrLine] = field(default_factory=list)
    page_no: int = 1

    @property
    def text(self) -> str:
        return " ".join(line.text.strip() for line in self.lines if line.text.strip())

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            min(line.bbox[0] for line in self.lines),
            min(line.bbox[1] for line in self.lines),
            max(line.bbox[2] for line in self.lines),
            max(line.bbox[3] for line in self.lines),
        )

    @property
    def confidence(self) -> float:
        scores = [line.confidence for line in self.lines if line.confidence is not None]
        if not scores:
            return 0.0
        return float(sum(scores) / len(scores))

    def low_confidence_lines(self, min_conf: float) -> list[OcrLine]:
        return [line for line in self.lines if line.is_low_confidence(min_conf)]

    def has_low_confidence(self, min_conf: float) -> bool:
        """True when at least one line is below the threshold.

        The block flag is an ``any``, never a mean: averaging hides one bad
        line inside a long clean paragraph, which is exactly the case the
        knowledge administrator must be told about.
        """

        return bool(self.low_confidence_lines(min_conf))


def merge_paragraphs(
    lines: list[OcrLine],
    *,
    page_no: int = 1,
    line_gap_ratio: float = LINE_GAP_RATIO,
    x_drift: float = X_DRIFT,
) -> list[Paragraph]:
    """Group lines (already in reading order) into paragraphs."""

    paragraphs: list[Paragraph] = []
    current: Paragraph | None = None
    prev: OcrLine | None = None
    for line in lines:
        if not line.text.strip():
            # An empty line carries no geometry to compare against; skipping it
            # keeps the paragraph open instead of inventing a break.
            continue
        if current is None or prev is None:
            current = Paragraph(lines=[line], page_no=page_no)
            paragraphs.append(current)
            prev = line
            continue
        height = max(1.0, prev.bbox[3] - prev.bbox[1])
        gap = line.bbox[1] - prev.bbox[3]
        drift = abs(line.bbox[0] - prev.bbox[0])
        same = gap <= line_gap_ratio * height and drift <= x_drift
        if same:
            current.lines.append(line)
        else:
            current = Paragraph(lines=[line], page_no=page_no)
            paragraphs.append(current)
        prev = line
    return paragraphs
