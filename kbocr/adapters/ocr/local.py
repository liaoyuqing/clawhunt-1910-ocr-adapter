"""Local OCR adapter: recognition inside the customer VPC, no outbound calls.

The adapter owns the contract (``recognize(image_bytes) -> list[OcrLine]``)
and delegates the pixels to a backend chosen by ``KB_OCR_BACKEND``.  Every
backend ships its own weights, so nothing here reaches the network.
"""

from __future__ import annotations

from dataclasses import replace

from ...config import OcrSettings
from ...ocr_engine import imaging
from .backends import Backend, select_backend
from .base import OcrLine


class LocalOcrAdapter:
    """Runs OCR on this machine (or inside the customer VPC) only."""

    provider = "local"

    def __init__(
        self,
        settings: OcrSettings | None = None,
        *,
        backend: str | None = None,
        engine: Backend | None = None,
    ) -> None:
        base = settings or OcrSettings.from_env()
        self.settings = replace(base, backend=backend) if backend else base
        self._engine = engine or select_backend(self.settings)

    @property
    def backend_name(self) -> str:
        return self._engine.name

    @property
    def engine(self) -> Backend:
        return self._engine

    def recognize(self, image_bytes: bytes) -> list[OcrLine]:
        """Recognise one page image and return its lines in reading order."""

        img = imaging.decode_image(image_bytes)
        return self._engine.recognize(img)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"LocalOcrAdapter(backend={self.backend_name!r})"
