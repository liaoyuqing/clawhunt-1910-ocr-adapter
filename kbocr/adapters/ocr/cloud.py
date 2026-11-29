"""Cloud OCR adapter - interface only, deliberately not implemented.

The order states that OCR must run inside the customer VPC and that no
third-party SDK may send data abroad, so this adapter exists to make the
``KB_OCR_PROVIDER=cloud`` switch meaningful and to fail loudly when it is
selected without a contract.  It never performs a network call.
"""

from __future__ import annotations

from ...config import OcrSettings
from .base import OcrCloudError, OcrLine


class CloudOcrAdapter:
    """Placeholder provider; raises on use instead of hanging."""

    provider = "cloud"

    def __init__(self, settings: OcrSettings | None = None, *, client=None) -> None:
        self.settings = settings or OcrSettings.from_env()
        self._client = client

    @property
    def endpoint(self) -> str | None:
        return self.settings.cloud_endpoint

    def recognize(self, image_bytes: bytes) -> list[OcrLine]:
        """Fail fast: no cloud contract is configured for this delivery."""

        detail = (
            f"endpoint {self.endpoint!r} is configured but the provider contract"
            " is not part of this delivery"
            if self.endpoint
            else "KB_OCR_CLOUD_ENDPOINT is not set"
        )
        raise OcrCloudError(
            "cloud OCR is not available in this delivery: " + detail
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "CloudOcrAdapter(unimplemented)"
