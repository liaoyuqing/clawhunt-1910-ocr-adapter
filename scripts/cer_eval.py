"""Evaluate character error rate of the local OCR adapter on the samples.

Usage (from the repository root)::

    python scripts/cer_eval.py                       # default backend
    python scripts/cer_eval.py --backend onnx        # PP-OCR models on ONNX
    python scripts/cer_eval.py --backend paddle      # PaddleOCR, needs weights
    python scripts/cer_eval.py --json docs/checks/cer-onnx.json

It renders the fictional sample pages, recognises them through the adapter
exactly as the ingestion pipeline does, compares against the hand-written
ground truth and exits non-zero when any sample exceeds the 10% budget.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kbocr.adapters.ocr.factory import get_adapter  # noqa: E402
from kbocr.config import OcrSettings  # noqa: E402
from kbocr.metrics import CerResult, aggregate, character_error_rate  # noqa: E402
from kbocr.samples.render import build_samples  # noqa: E402

THRESHOLD = 0.10


def _png_bytes(page) -> bytes:
    import io

    buffer = io.BytesIO()
    page.image.save(buffer, format="PNG", dpi=(page.dpi, page.dpi))
    return buffer.getvalue()


def evaluate(backend: str | None) -> list[CerResult]:
    """Run every sample through the adapter and measure CER."""

    env = {
        "KB_OCR_PROVIDER": "local",
        "KB_OCR_MIN_CONF": "0.6",
    }
    if backend:
        env["KB_OCR_BACKEND"] = backend
    settings = OcrSettings.from_env(env)
    adapter = get_adapter(settings=settings)
    results: list[CerResult] = []
    for page in build_samples():
        started = time.perf_counter()
        lines = adapter.recognize(_png_bytes(page))
        elapsed = time.perf_counter() - started
        hypothesis = "\n".join(line.text for line in lines)
        result = character_error_rate(page.gt_text, hypothesis, name=page.name)
        results.append(result)
        print(
            f"{page.name}: cer={result.cer:.4f} cer_raw={result.cer_raw:.4f} "
            f"ref={result.ref_chars} edits={result.edit_distance} "
            f"lines={len(lines)}/{len(page.text_lines)} {elapsed:.1f}s"
        )
        print(f"  gt   : {page.gt_text.splitlines()[0]}")
        print(f"  ocr  : {lines[0].text if lines else '<none>'}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=None, help="auto|onnx|paddle")
    parser.add_argument("--json", default=None, help="write the numbers as JSON")
    args = parser.parse_args(argv)

    results = evaluate(args.backend)
    overall = aggregate(results)
    print(
        f"overall: cer={overall.cer:.4f} cer_raw={overall.cer_raw:.4f} "
        f"ref={overall.ref_chars} edits={overall.edit_distance}"
    )
    payload = {
        "threshold": THRESHOLD,
        "backend": args.backend or "auto",
        "samples": [r.to_dict() for r in results],
        "overall": overall.to_dict(),
    }
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"json written to {out}")
    failures = [r for r in results if r.cer > THRESHOLD]
    if overall.cer > THRESHOLD or failures:
        for f in failures:
            print(f"FAIL {f.name}: cer={f.cer:.4f} > {THRESHOLD:.2f}")
        return 1
    print(f"PASS all samples within {THRESHOLD:.0%} CER")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
