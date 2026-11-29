"""Print what this machine can actually run, before any test is launched.

Usage::

    python scripts/check_env.py

The report is written to stdout and, with ``--json``, to a file so the
delivery evidence can quote the exact versions behind the CER numbers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRACKED = (
    ("rapidocr_onnxruntime", "rapidocr-onnxruntime"),
    ("onnxruntime", "onnxruntime"),
    ("paddleocr", "paddleocr"),
    ("pymupdf", "PyMuPDF"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("pytest", "pytest"),
)


def _version(module: str) -> str | None:
    if importlib.util.find_spec(module) is None:
        return None
    try:
        from importlib.metadata import version

        name = dict(TRACKED).get(module, module)
        return version(name)
    except Exception:  # pragma: no cover - metadata can be missing in odd installs
        return "unknown"


def collect() -> dict[str, object]:
    from kbocr.adapters.ocr.backends import available_backends
    from kbocr.config import OcrSettings
    from kbocr.fonts import font_source

    settings = OcrSettings.from_env({})
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {label: _version(module) for module, label in TRACKED},
        "available_backends": available_backends(),
        "default_settings": {
            "provider": settings.provider,
            "backend": settings.backend,
            "min_conf": settings.min_conf,
            "dpi": settings.dpi,
            "deskew": settings.deskew,
            "denoise": settings.denoise,
        },
        "font": font_source(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    report = collect()
    print(f"python     : {report['python']}")
    print(f"platform   : {report['platform']}")
    print(f"font       : {report['font']}")
    print(f"backends   : {', '.join(report['available_backends']) or '<none>'}")
    print("packages   :")
    for label, version in report["packages"].items():
        print(f"  {label:<24} {version or '<not installed>'}")
    print("settings   :")
    for key, value in report["default_settings"].items():
        print(f"  {key:<24} {value}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"json written to {out}")
    return 0 if report["available_backends"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
