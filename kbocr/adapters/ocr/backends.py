"""Recognition backends behind :class:`LocalOcrAdapter`.

Two engines share one contract, so the adapter - and everything above it -
does not need to know which one runs:

``paddle``  PaddleOCR on CPU.  The engine named in the order and the default
            here.  Its detection, classification and recognition weights are
            committed under ``kbocr/assets/paddle``, so a fresh clone runs
            with no download; ``KB_OCR_MODEL_DIR`` points at a mounted volume
            instead when the customer ships its own copy.
``onnx``    RapidOCR: the same PP-OCR models exported to ONNX and run on
            ONNXRuntime.  Kept because it needs no native PaddlePaddle build,
            and it is the fallback where PaddlePaddle cannot be installed.
            The CER report carries a measurement for both engines.

Selection is explicit (``KB_OCR_BACKEND``) or automatic.  A backend whose
runtime dependency or model files are missing raises
:class:`OcrBackendUnavailable` naming what is absent - it never downloads
weights at run time and never silently falls back to another engine, because
a silent fallback would hide a broken deployment behind plausible text.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from ...config import OcrSettings
from ...ocr_engine import imaging
from .base import OcrBackendUnavailable, OcrLine

BACKEND_NAMES = ("auto", "paddle", "onnx")

# Weights committed with the package: det/, rec/ and cls/ subdirectories.
BUNDLED_MODELS = Path(__file__).resolve().parent.parent.parent / "assets" / "paddle"

MODEL_SUBDIRS = ("det", "rec", "cls")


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


def _is_ascii(path: Path) -> bool:
    """True when the absolute path is pure ASCII."""

    try:
        str(path).encode("ascii")
    except UnicodeEncodeError:
        return False
    return True


def ascii_model_path(root: Path) -> Path:
    """A path PaddlePaddle's native loader can open.

    Paddle's C++ inference layer opens model files with a narrow-character
    call, so a directory whose name contains non-ASCII characters cannot be
    read - the error is an opaque 'cannot open file'.  Rather than telling
    every operator to avoid such paths, the tree is copied once into a
    temporary ASCII directory and that copy is used.
    """

    if _is_ascii(root):
        return root
    target = Path(tempfile.gettempdir()) / "kbocr-models" / _digest(str(root))
    marker = target / ".complete"
    if not marker.is_file():
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(root, target)
        marker.write_text(str(root), encoding="utf-8")
    return target


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def missing_model_files(root: Path) -> list[str]:
    """Model files absent from ``root``, empty when the tree is complete."""

    missing: list[str] = []
    for name in MODEL_SUBDIRS:
        directory = root / name
        if not directory.is_dir():
            missing.append(f"{name}/ (directory)")
            continue
        for suffix in (".pdmodel", ".pdiparams"):
            if not any(directory.glob(f"*{suffix}")):
                missing.append(f"{name}/*{suffix}")
    return missing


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


class PaddleBackend:
    """PaddleOCR on CPU, reading detection/cls/recognition weights from disk."""

    name = "paddle"

    def __init__(self, settings: OcrSettings) -> None:
        self.settings = settings
        self._engine = None

    def model_root(self) -> Path:
        """Directory holding ``det/``, ``rec/`` and ``cls/``.

        ``KB_OCR_MODEL_DIR`` wins when set, so a deployment can mount its own
        copy; otherwise the weights committed with the package are used.
        """

        if self.settings.model_dir:
            return Path(self.settings.model_dir)
        return BUNDLED_MODELS

    def _load(self):
        if self._engine is not None:
            return self._engine
        root = self.model_root()
        if not root.is_dir():
            raise OcrBackendUnavailable(f"model directory not found: {root}")
        missing = missing_model_files(root)
        if missing:
            raise OcrBackendUnavailable(
                f"model directory {root} is incomplete; missing " + ", ".join(missing)
            )
        root = ascii_model_path(root)
        if not _installed("paddleocr"):
            raise OcrBackendUnavailable(
                "paddleocr is not installed; install the CPU wheel pinned in"
                " requirements-paddle.txt or select KB_OCR_BACKEND=onnx"
            )
        import paddle  # type: ignore  # noqa: F401

        from paddleocr import PaddleOCR  # type: ignore

        self._engine = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            show_log=False,
            use_gpu=False,
            det_model_dir=str(root / "det"),
            rec_model_dir=str(root / "rec"),
            cls_model_dir=str(root / "cls"),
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


def available_backends() -> list[str]:
    """Backends whose runtime dependency is importable in this process."""

    names: list[str] = []
    if _installed("paddleocr") and _installed("paddle"):
        names.append("paddle")
    if _installed("rapidocr_onnxruntime"):
        names.append("onnx")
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
                "no OCR engine is installed; install requirements-paddle.txt"
                " (paddleocr) or requirements-ocr.txt (rapidocr-onnxruntime)"
            )
        name = installed[0]
    if name == "paddle":
        return PaddleBackend(settings)
    if name == "onnx":
        return OnnxBackend(settings)
    raise OcrBackendUnavailable(
        f"KB_OCR_BACKEND={name!r} is not supported; allowed: " + ", ".join(BACKEND_NAMES)
    )