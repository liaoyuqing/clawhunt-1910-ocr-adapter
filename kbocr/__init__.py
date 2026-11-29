"""Knowledge-base OCR adapter layer.

Public entry points:

* ``kbocr.adapters.ocr.factory.get_adapter`` - pick an adapter from the environment.
* ``kbocr.pipelines.ocr_ingest.ingest_image`` / ``ingest_pdf`` - turn page bytes
  into ``ocr_text`` blocks that keep their page number.
"""

from .config import ConfigError, OcrSettings

__all__ = ["OcrSettings", "ConfigError"]
__version__ = "1.0.0"
