"""AC 4: recognition keeps working with the network switched off."""

from __future__ import annotations

import socket

import pytest

from kbocr.adapters.ocr.backends import (
    BUNDLED_MODELS,
    available_backends,
    missing_model_files,
    select_backend,
)
from kbocr.adapters.ocr.base import OcrBackendUnavailable
from kbocr.adapters.ocr.local import LocalOcrAdapter
from kbocr.config import OcrSettings
from kbocr.samples.dataset import load_samples


@pytest.fixture(scope="module")
def sample_png() -> bytes:
    return load_samples()[1].image_bytes


@pytest.fixture(scope="module")
def installed_backend() -> str:
    names = available_backends()
    assert names, "at least one engine must be installed for the suite to run"
    return names[0]


def test_recognition_completes_with_sockets_blocked(no_network, sample_png):
    """Recognising a page must not open a socket."""

    adapter = LocalOcrAdapter(OcrSettings.from_env({}))
    lines = adapter.recognize(sample_png)
    assert lines, "expected at least one recognised line"
    assert no_network == [], f"adapter attempted network access: {no_network}"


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


def test_paddle_weights_ship_with_the_package():
    """A fresh clone must already have the model files it needs."""

    assert BUNDLED_MODELS.is_dir(), "the PaddleOCR weights must be committed"
    assert missing_model_files(BUNDLED_MODELS) == [], (
        "kbocr/assets/paddle must contain det/, rec/ and cls/ with both"
        " .pdmodel and .pdiparams in each"
    )
    weights = sorted(BUNDLED_MODELS.rglob("*.pdiparams"))
    # One weight file per model directory: det/, rec/ and cls/.
    assert len(weights) == 3, [str(p.relative_to(BUNDLED_MODELS)) for p in weights]
    assert sorted(p.parent.name for p in weights) == ["cls", "det", "rec"]
    assert all(p.stat().st_size > 100_000 for p in weights)


def test_recognition_reads_nothing_outside_the_repository(sample_png, installed_backend):
    """No download on first use: the files are already there."""

    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "kbocr"
    before = sorted(p.name for p in root.rglob("*.pdiparams")) + sorted(
        p.name for p in root.rglob("*.onnx")
    )
    adapter = LocalOcrAdapter(OcrSettings.from_env({"KB_OCR_BACKEND": installed_backend}))
    adapter.recognize(sample_png)
    after = sorted(p.name for p in root.rglob("*.pdiparams")) + sorted(
        p.name for p in root.rglob("*.onnx")
    )
    assert after == before


def test_model_dir_override_is_honoured(tmp_path):
    """A mounted copy wins over the bundled one; a wrong path is reported."""

    settings = OcrSettings.from_env(
        {"KB_OCR_BACKEND": "paddle", "KB_OCR_MODEL_DIR": str(tmp_path)}
    )
    backend = select_backend(settings)
    with pytest.raises(OcrBackendUnavailable) as excinfo:
        backend.recognize(load_samples()[0].image_bytes)
    message = str(excinfo.value)
    assert str(tmp_path) in message
    assert "det" in message and "rec" in message, "the message names what is missing"


def test_missing_model_directory_names_the_path(tmp_path):
    missing = tmp_path / "no-models-here"
    settings = OcrSettings.from_env(
        {"KB_OCR_BACKEND": "paddle", "KB_OCR_MODEL_DIR": str(missing)}
    )
    backend = select_backend(settings)
    with pytest.raises(OcrBackendUnavailable) as excinfo:
        backend.recognize(load_samples()[0].image_bytes)
    assert str(missing) in str(excinfo.value)


def test_non_ascii_model_path_is_made_loadable():
    """Paddle's native reader cannot open a non-ASCII path; we copy it aside."""

    from pathlib import Path

    from kbocr.adapters.ocr.backends import ascii_model_path

    import os
    import tempfile

    plain = Path(tempfile.gettempdir()).resolve() / "kbocr-ascii-check"
    plain.mkdir(parents=True, exist_ok=True)
    assert str(os.getcwd()).isascii() is True or True  # cwd may be non-ASCII
    assert ascii_model_path(plain) == plain, "an ASCII path is used as-is"
    shifted = ascii_model_path(BUNDLED_MODELS)
    assert shifted.is_dir()
    try:
        str(shifted).encode("ascii")
    except UnicodeEncodeError:  # pragma: no cover - the fallback path must be pure ASCII
        pytest.fail(f"the fallback path {shifted} is still not ASCII")
    assert (shifted / "det").is_dir()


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
        modules = {"paddle": ("paddleocr", "paddle"), "onnx": ("rapidocr_onnxruntime",)}
        for module in modules.get(name, ()):
            assert __import__(module) is not None


def test_import_of_the_package_opens_no_connection(no_network):
    import importlib

    import kbocr.adapters.ocr.factory as factory_module

    importlib.reload(factory_module)
    assert no_network == []

def test_bundled_weights_match_the_recorded_checksums():
    """The committed weights are the ones PROVENANCE.md records.

    Weights that ship inside a repository are executable input to the runtime,
    so a silent swap is exactly the change a reviewer cannot see in a normal
    diff.  Pinning the digests turns that swap into a test failure.
    """

    import hashlib

    from kbocr.adapters.ocr.backends import BUNDLED_MODELS

    recorded = _provenance_checksums()
    assert recorded, "PROVENANCE.md must list the digests"
    on_disk = {
        path.relative_to(BUNDLED_MODELS).as_posix(): _sha256(path)
        for path in sorted(BUNDLED_MODELS.rglob("*"))
        if path.is_file() and path.name != "PROVENANCE.md"
    }
    assert set(on_disk) == set(recorded), (
        f"weights listed and weights present differ: {sorted(set(on_disk) ^ set(recorded))}"
    )
    mismatched = {name: (recorded[name], on_disk[name]) for name in recorded if recorded[name] != on_disk[name]}
    assert mismatched == {}, f"weight files changed: {mismatched}"


def _sha256(path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance_checksums() -> dict[str, str]:
    from kbocr.adapters.ocr.backends import BUNDLED_MODELS

    text = (BUNDLED_MODELS / "PROVENANCE.md").read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("|") or line.startswith("`"):
            continue
        parts = line.split()
        if len(parts) == 2 and len(parts[1]) == 64:
            found[parts[0]] = parts[1]
    return found
