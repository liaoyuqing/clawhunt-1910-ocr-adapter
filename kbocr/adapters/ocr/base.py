"""The OCR contract shared by every provider.

An adapter turns page-image bytes into recognised lines.  Each line carries
the text, its box in page pixels and the recogniser confidence.  ``None``
means the provider cannot report a confidence; such a line counts as
unverified and is therefore flagged for human review downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

BBox = tuple[float, float, float, float]


class OcrError(RuntimeError):
    """Base class for adapter failures a caller can react to."""


class OcrBackendUnavailable(OcrError):
    """The local recogniser or its model files are not available."""


class OcrCloudError(OcrError):
    """The cloud provider is not configured or answered with an error."""


@dataclass(frozen=True)
class OcrLine:
    """One recognised text line.

    ``bbox`` is ``(x0, y0, x1, y1)`` in page-image pixels, origin at the
    top-left corner.
    """

    text: str
    bbox: BBox
    confidence: float | None = None

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError("bbox must contain exactly four values: x0, y0, x1, y1")
        x0, y0, x1, y1 = self.bbox
        if x1 < x0 or y1 < y0:
            raise ValueError(f"bbox must be ordered as (x0, y0, x1, y1), got {self.bbox!r}")

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def is_low_confidence(self, min_conf: float) -> bool:
        """True when the line needs a human check.

        A missing confidence is treated as low confidence, so an unverified
        line is never silently trusted.  The comparison is strict: a line
        exactly at the threshold is acceptable.
        """

        if self.confidence is None:
            return True
        return self.confidence < min_conf

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": [float(v) for v in self.bbox],
            "confidence": None if self.confidence is None else round(float(self.confidence), 4),
        }


@runtime_checkable
class OcrAdapter(Protocol):
    """Structural type satisfied by every provider adapter."""

    provider: str

    def recognize(self, image_bytes: bytes) -> list[OcrLine]:
        """Recognise one page image and return its lines."""
