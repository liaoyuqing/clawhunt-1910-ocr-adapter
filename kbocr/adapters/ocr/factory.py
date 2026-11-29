"""Adapter selection driven by environment variables.

``KB_OCR_PROVIDER`` picks the provider.  An unknown value is a configuration
error and fails at construction time; it never falls back silently.  The
factory re-reads the environment on every call so that a process which
changes the variable (tests, for example) gets what it asked for, while an
adapter instance already handed out keeps its own provider.
"""

from __future__ import annotations

from collections.abc import Mapping

from ...config import OcrSettings
from .base import OcrAdapter
from .cloud import CloudOcrAdapter
from .local import LocalOcrAdapter

_REGISTRY = {
    "local": LocalOcrAdapter,
    "cloud": CloudOcrAdapter,
}


def get_adapter(
    env: Mapping[str, str] | None = None,
    *,
    settings: OcrSettings | None = None,
    **kwargs,
) -> OcrAdapter:
    """Return the adapter selected by ``KB_OCR_PROVIDER``.

    Raises :class:`~kbocr.config.ConfigError` (a ``ValueError``) when the
    variable holds an unsupported value; the message lists what is allowed.
    """

    cfg = settings or OcrSettings.from_env(env)
    try:
        cls = _REGISTRY[cfg.provider]
    except KeyError as exc:  # defensive: config already validated
        raise ValueError(
            f"KB_OCR_PROVIDER={cfg.provider!r} is not supported; "
            f"allowed values: {', '.join(sorted(_REGISTRY))}"
        ) from exc
    return cls(cfg, **kwargs)


def provider_names() -> tuple[str, ...]:
    """Providers the factory can build, for logging and diagnostics."""

    return tuple(sorted(_REGISTRY))
