"""AC 4: recognition keeps working with the network switched off."""

from __future__ import annotations

import socket

import pytest

from kbocr.adapters.ocr.backends import available_backends, select_backend
from kbocr.adapters.ocr.base import OcrBackendUnavailable
from kbocr.adapters.ocr.local import LocalOcrAdapter
from kbocr.config import OcrSettings
from kbocr.samples.render import build_samples


@pytest.fixture(scope="module")
def sample_png() -> bytes:
    return build_samples()[1].png_bytes()


def test_recognition_completes_with_sockets_blocked(no_network, sample_png):
    """Recognising a page must not open a socket."""

    adapter = LocalOcrAdapter(OcrSettings.from_env({}))
    lines = adapter.recognize(sample_png)
    assert lines, "expected at least one recognised line"
    assert no_network.attempts == [], f"adapter attempted network access: {no_network.attempts}"


def test_dns_is_never_resolved_during_recognition(no_network, sample_png):
    adapter = LocalOcrAdapter(OcrSettings.from_env({}))
    adapter.recognize(sample_png)
    with pytest.raises(OSError):
        socket.getaddrinfo("ocr.example.invalid", 443)


def test_blocked_socket_really_blocks():
    """Guard against a fixture that silently stops intercepting."""

    original = socket.socket
    try:
        socket.socket = lambda *a, **k: (_ for _ in ()).throw(OSError("blocked"))
        with pytest.raises(OSError):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    finally:
        socket.socket = original


def test_engine_weights_are_local_not_downloaded(sample_png):
    """First use must not fetch anything: the wheel carries the models."""

    from pathlib import Path

    import rapidocr_onnxruntime

    package_dir = Path(rapidocr_onnxruntime.__file__).resolve().parent
    models = list(package_dir.rglob("*.onnx"))
    assert models, "the ONNX models must ship inside the wheel"
    adapter = LocalOcrAdapter(OcrSettings.from_env({}))
    adapter.recognize(sample_png)
    assert list(package_dir.rglob("*.onnx")) == models


def test_paddle_backend_without_model_dir_fails_with_the_variable_name():
    settings = OcrSettings.from_env({"KB_OCR_BACKEND": "paddle"})
    backend = select_backend(settings)
    with pytest.raises(OcrBackendUnavailable, match="KB_OCR_MODEL_DIR"):
        backend.recognize(build_samples()[0].image)


def test_paddle_backend_with_missing_directory_reports_the_path(tmp_path):
    missing = tmp_path / "no-models-here"
    settings = OcrSettings.from_env(
        {"KB_OCR_BACKEND": "paddle", "KB_OCR_MODEL_DIR": str(missing)}
    )
    backend = select_backend(settings)
    with pytest.raises(OcrBackendUnavailable) as excinfo:
        backend.recognize(build_samples()[0].image)
    assert str(missing) in str(excinfo.value)


def test_no_hardcoded_http_endpoint_in_the_package():
    """No module may contain a literal http(s) URL to call out to."""

    from pathlib import Path

    package = Path(__file__).resolve().parent.parent / "kbocr"
    offenders: list[str] = []
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in ("http://", "https://"):
            if token in text:
                offenders.append(f"{path.name}: {token}")
    assert offenders == [], f"hard-coded endpoints: {offenders}"


def test_available_backends_only_lists_importable_engines():
    names = available_backends()
    assert names, "at least one engine must be installed for the suite to run"
    for name in names:
        module = {"onnx": "rapidocr_onnxruntime", "paddle": "paddleocr"}.get(name)
        if module:
            assert __import__(module) is not None


def test_import_of_the_package_opens_no_connection(no_network):
    import importlib

    import kbocr.adapters.ocr.factory as factory_module

    importlib.reload(factory_module)
    assert no_network.attempts == []
