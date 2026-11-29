"""AC 3: KB_OCR_PROVIDER selects the matching adapter."""

from __future__ import annotations

import pytest

from kbocr.adapters.ocr.cloud import CloudOcrAdapter
from kbocr.adapters.ocr.factory import get_adapter, provider_names
from kbocr.adapters.ocr.local import LocalOcrAdapter
from kbocr.config import ConfigError, OcrSettings


def test_local_provider_builds_the_local_adapter():
    adapter = get_adapter({"KB_OCR_PROVIDER": "local"})
    assert isinstance(adapter, LocalOcrAdapter)
    assert adapter.provider == "local"


def test_cloud_provider_builds_the_cloud_adapter():
    adapter = get_adapter({"KB_OCR_PROVIDER": "cloud"})
    assert isinstance(adapter, CloudOcrAdapter)
    assert adapter.provider == "cloud"


def test_provider_switch_changes_the_class_not_just_a_flag():
    local = get_adapter({"KB_OCR_PROVIDER": "local"})
    cloud = get_adapter({"KB_OCR_PROVIDER": "cloud"})
    assert type(local) is not type(cloud)
    assert isinstance(local, LocalOcrAdapter) and not isinstance(local, CloudOcrAdapter)
    assert isinstance(cloud, CloudOcrAdapter) and not isinstance(cloud, LocalOcrAdapter)


def test_unset_provider_defaults_to_local():
    adapter = get_adapter({})
    assert isinstance(adapter, LocalOcrAdapter)


def test_empty_provider_is_treated_as_unset():
    adapter = get_adapter({"KB_OCR_PROVIDER": "   "})
    assert isinstance(adapter, LocalOcrAdapter)


def test_unknown_provider_raises_and_lists_the_allowed_values():
    with pytest.raises(ConfigError) as excinfo:
        get_adapter({"KB_OCR_PROVIDER": "ollama"})
    message = str(excinfo.value)
    assert "ollama" in message
    assert "local" in message and "cloud" in message
    assert isinstance(excinfo.value, ValueError)


def test_provider_name_is_case_insensitive():
    assert isinstance(get_adapter({"KB_OCR_PROVIDER": "LOCAL"}), LocalOcrAdapter)
    assert isinstance(get_adapter({"KB_OCR_PROVIDER": "Cloud"}), CloudOcrAdapter)


def test_provider_list_is_stable():
    assert provider_names() == ("cloud", "local")


def test_already_built_adapter_keeps_its_provider_after_env_switch(monkeypatch):
    monkeypatch.setenv("KB_OCR_PROVIDER", "local")
    first = get_adapter()
    monkeypatch.setenv("KB_OCR_PROVIDER", "cloud")
    second = get_adapter()
    assert isinstance(first, LocalOcrAdapter)
    assert isinstance(second, CloudOcrAdapter)


def test_cloud_adapter_fails_fast_instead_of_hanging():
    from kbocr.adapters.ocr.base import OcrCloudError

    adapter = get_adapter({"KB_OCR_PROVIDER": "cloud"})
    with pytest.raises(OcrCloudError, match="KB_OCR_CLOUD_ENDPOINT"):
        adapter.recognize(b"not-an-image")


def test_cloud_adapter_reports_configured_endpoint_when_it_cannot_run():
    from kbocr.adapters.ocr.base import OcrCloudError

    adapter = get_adapter(
        {"KB_OCR_PROVIDER": "cloud", "KB_OCR_CLOUD_ENDPOINT": "https://ocr.example.invalid/v1"}
    )
    with pytest.raises(OcrCloudError) as excinfo:
        adapter.recognize(b"x")
    assert "ocr.example.invalid" in str(excinfo.value)


def test_settings_are_validated_eagerly():
    assert OcrSettings.from_env({"KB_OCR_PROVIDER": "local"}).provider == "local"
    with pytest.raises(ConfigError):
        OcrSettings.from_env({"KB_OCR_MIN_CONF": "1.4"})
    with pytest.raises(ConfigError):
        OcrSettings.from_env({"KB_OCR_DPI": "10"})
