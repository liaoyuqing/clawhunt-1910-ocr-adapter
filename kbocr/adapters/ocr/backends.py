"""Recognition backends behind :class:`LocalOcrAdapter`.

Two engines share one contract, so the adapter - and everything above it -
does not need to know which one runs:

``onnx``    RapidOCR: the PP-OCR detection and recognition models exported to
            ONNX, running on ONNXRuntime.  CPU only, models ship inside the
            wheel, no download at run time.  This is the default and the
            engine the CER numbers in the report were measured on.
``paddle``  PaddleOCR on CPU, with the model files on a mounted volume.  The
            reference implementation named in the order; used when the
            customer mounts ``KB_OCR_MODEL_DIR``.

Selection is explicit (``KB_OCR_BACKEND``) or automatic.  A backend whose
runtime dependency or model files are missing raises
:class:`OcrBackendUnavailable` naming what is absent - it never downloads
weights and never silently falls back to another engine, because a silent
fallback would hide a broken deployment behind plausible-looking text.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from ...config import OcrSettings
from ...ocr_engine import imaging
from .base import OcrBackendUnavailable, OcrLine

BACKEND_NAMES = ("auto", "onnx", "paddle")


@runtime_checkable
class Backend(Protocol):
    """What a recogniser backend must provide."""

    name: str

    def recognize(self, img: Image.Image) -> list[OcrLine]:
        """Return recognised lines for one page image."""


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _prepare(img: Image.Image, settings: OcrSettings) -> Image.Image:
    """Denoise and deskew before detection.

    A tilted page loses whole lines to the detector, and one speck of dust can
    merge two words, so both artefacts are removed before the engine sees the
    pixels.
    """

    prepared, _angle = imaging.preprocess(
        img, deskew_page=settings.deskew, denoise_size=settings.denoise
    )
    return prepared


class OnnxBackend:
    """RapidOCR: PP-OCR detection + recognition models on ONNXRuntime."""

    name = "onnx"

    def __init__(self, settings: OcrSettings) -> None:
        self.settings = settings
        self._engine = None

    def _load(self):
        if self._engine is not None:
            return self._engine
        if not _installed("rapidocr_onnxruntime"):
            raise OcrBackendUnavailable(
                "rapidocr-onnxruntime is not installed; install"
                " requirements-ocr.txt (pip install rapidocr-onnxruntime)"
            )
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        kwargs: dict[str, object] = {}
        if self.settings.model_dir:
            model_dir = Path(self.settings.model_dir)
            if not model_dir.is_dir():
                raise OcrBackendUnavailable(f"model directory not found: {model_dir}")
            kwargs["det_model_path"] = str(model_dir / "det.onnx")
            kwargs["rec_model_path"] = str(model_dir / "rec.onnx")
            kwargs["cls_model_path"] = str(model_dir / "cls.onnx")
        self._engine = RapidOCR(**kwargs)
        return self._engine

    def recognize(self, img: Image.Image) -> list[OcrLine]:
        engine = self._load()
        prepared = _prepare(img, self.settings)
        raw, _elapse = engine(np.asarray(prepared.convert("RGB")))
        return _lines_from_entries(raw)


class PaddleBackend:
    """PaddleOCR on CPU with the model directory mounted read-only."""

    name = "paddle"

    def __init__(self, settings: OcrSettings) -> None:
        self.settings = settings
        self._engine = None

    def _load(self):
        if self._engine is not None:
            return self._engine
        model_dir = self.settings.model_dir
        if not model_dir:
            raise OcrBackendUnavailable(
                "KB_OCR_MODEL_DIR is not set; mount the PaddleOCR model volume"
                " and point KB_OCR_MODEL_DIR at it"
            )
        path = Path(model_dir)
        if not path.is_dir():
            raise OcrBackendUnavailable(f"model directory not found: {path}")
        if not _installed("paddleocr"):
            raise OcrBackendUnavailable(
                "paddleocr is not installed; install the CPU wheel pinned in"
                " requirements-paddle.txt or select KB_OCR_BACKEND=onnx"
            )
        from paddleocr import PaddleOCR  # type: ignore

        self._engine = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            show_log=False,
            det_model_dir=str(path / "det"),
            rec_model_dir=str(path / "rec"),
            cls_model_dir=str(path / "cls"),
        )
        return self._engine

    def recognize(self, img: Image.Image) -> list[OcrLine]:
        engine = self._load()
        prepared = _prepare(img, self.settings)
        raw = engine.ocr(np.asarray(prepared.convert("RGB")), cls=True)
        entries = []
        for page in raw or []:
            for entry in page or []:
                box, payload = entry[0], entry[1]
                entries.append([box, payload[0], payload[1]])
        return _lines_from_entries(entries)


def _lines_from_entries(entries) -> list[OcrLine]:
    """Normalise engine output into :class:`OcrLine` and sort it for reading."""

    lines: list[OcrLine] = []
    for entry in entries or []:
        box, text, score = entry[0], entry[1], entry[2]
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        if not xs or not ys:
            continue
        lines.append(
            OcrLine(
                text=str(text),
                bbox=(min(xs), min(ys), max(xs), max(ys)),
                confidence=float(score),
            )
        )
    return sort_reading_order(lines)


def sort_reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Top-to-bottom, then left-to-right, tolerant of a few pixels of skew."""

    return sorted(lines, key=lambda line: (round(line.bbox[1] / 12.0), line.bbox[0]))


def available_backends() -> list[str]:
    """Backends whose runtime dependency is importable in this process."""

    names: list[str] = []
    if _installed("rapidocr_onnxruntime"):
        names.append("onnx")
    if _installed("paddleocr"):
        names.append("paddle")
    return names


def select_backend(settings: OcrSettings) -> Backend:
    """Build the backend named by ``settings.backend``.

    ``auto`` takes the first engine that is actually installed and raises with
    the install hint when none is, rather than pretending to work.
    """

    name = settings.backend
    if name == "auto":
        installed = available_backends()
        if not installed:
            raise OcrBackendUnavailable(
                "no OCR engine is installed; install requirements-ocr.txt"
                " (rapidocr-onnxruntime) or requirements-paddle.txt"
            )
        name = installed[0]
    if name == "onnx":
        return OnnxBackend(settings)
    if name == "paddle":
        return PaddleBackend(settings)
    raise OcrBackendUnavailable(
        f"KB_OCR_BACKEND={name!r} is not supported; allowed: " + ", ".join(BACKEND_NAMES)
    )
