"""OCR adapters: protocol, local (VPC) implementation, cloud stub, factory."""

from .base import (
    BBox,
    OcrAdapter,
    OcrBackendUnavailable,
    OcrCloudError,
    OcrError,
    OcrLine,
)
from .cloud import CloudOcrAdapter
from .factory import get_adapter, provider_names
from .local import LocalOcrAdapter

__all__ = [
    "BBox",
    "OcrAdapter",
    "OcrLine",
    "OcrError",
    "OcrBackendUnavailable",
    "OcrCloudError",
    "LocalOcrAdapter",
    "CloudOcrAdapter",
    "get_adapter",
    "provider_names",
]
