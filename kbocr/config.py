"""Environment-driven configuration for the OCR adapter layer.

Every value comes from the environment; nothing sensitive is stored in the
repository.  Validation happens here so that a typo in ``KB_OCR_PROVIDER``
fails at start-up instead of silently falling back to another provider.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

DEFAULT_PROVIDER = "local"
DEFAULT_MIN_CONF = 0.6
DEFAULT_DPI = 200
DEFAULT_BACKEND = "auto"

ALLOWED_PROVIDERS = ("local", "cloud")
ALLOWED_BACKENDS = ("auto", "onnx", "paddle")


class ConfigError(ValueError):
    """Raised when an OCR environment variable holds an unusable value."""


def _clean(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name)
    if raw is None:
        return None
    raw = raw.strip()
    return raw or None


def _parse_float(
    env: Mapping[str, str],
    name: str,
    default: float,
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> float:
    raw = _clean(env, name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(
            f"{name} must be a number between {low} and {high}, got {raw!r}"
        ) from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _parse_int(
    env: Mapping[str, str], name: str, default: int, *, low: int, high: int
) -> int:
    raw = _clean(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(
            f"{name} must be an integer between {low} and {high}, got {raw!r}"
        ) from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _parse_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _clean(env, name)
    if raw is None:
        return default
    value = raw.lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean, got {raw!r}")


def _parse_choice(
    env: Mapping[str, str], name: str, default: str, allowed: tuple[str, ...]
) -> str:
    raw = _clean(env, name)
    value = (raw or default).lower()
    if value not in allowed:
        raise ConfigError(
            f"{name}={value!r} is not supported; allowed values: {', '.join(allowed)}"
        )
    return value


@dataclass(frozen=True)
class OcrSettings:
    """Validated OCR settings.

    ``provider`` selects the adapter (``local`` or ``cloud``), ``min_conf`` is
    the threshold below which a recognised line is flagged for human review,
    and ``dpi`` is the rasterisation density used for ``needs_ocr`` PDF pages.
    """

    provider: str = DEFAULT_PROVIDER
    min_conf: float = DEFAULT_MIN_CONF
    dpi: int = DEFAULT_DPI
    backend: str = DEFAULT_BACKEND
    deskew: bool = True
    denoise: int = 1
    model_dir: str | None = None
    cloud_endpoint: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OcrSettings":
        source = os.environ if env is None else env
        return cls(
            provider=_parse_choice(source, "KB_OCR_PROVIDER", DEFAULT_PROVIDER, ALLOWED_PROVIDERS),
            min_conf=_parse_float(source, "KB_OCR_MIN_CONF", DEFAULT_MIN_CONF),
            dpi=_parse_int(source, "KB_OCR_DPI", DEFAULT_DPI, low=72, high=600),
            backend=_parse_choice(source, "KB_OCR_BACKEND", DEFAULT_BACKEND, ALLOWED_BACKENDS),
            deskew=_parse_bool(source, "KB_OCR_DESKEW", True),
            denoise=_parse_int(source, "KB_OCR_DENOISE", 1, low=1, high=9),
            model_dir=_clean(source, "KB_OCR_MODEL_DIR"),
            cloud_endpoint=_clean(source, "KB_OCR_CLOUD_ENDPOINT"),
        )
