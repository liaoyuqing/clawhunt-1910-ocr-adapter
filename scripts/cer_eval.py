"""Evaluate character error rate of a local OCR adapter on committed samples.

Usage (from the repository root)::

    python scripts/cer_eval.py                       # default backend
    python scripts/cer_eval.py --backend paddle      # PaddleOCR (the engine in the order)
    python scripts/cer_eval.py --backend onnx        # PP-OCR models on ONNXRuntime
    python scripts/cer_eval.py --json docs/checks/cer-onnx.json

The script reads the PNG pages committed under ``samples/`` (never an
in-memory render, so the number does not depend on this machine's font),
sends them through the adapter exactly as the ingestion pipeline does,
compares against the committed ``*.gt.txt`` and exits non-zero when any
sample exceeds the 10% budget.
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
from kbocr.metrics import aggregate, character_error_rate  # noqa: E402
from kbocr.samples.dataset import load_samples  # noqa: E402

THRESHOLD = 0.10


def _adapter(backend: str | None):
    env = {"KB_OCR_PROVIDER": "local"}
    if backend:
        env["KB_OCR_BACKEND"] = backend
    return get_adapter(env)


def evaluate(samples_dir: str | None = None, backend: str | None = None):
    """Recognise every committed sample and score it against its transcript."""

    adapter = _adapter(backend)
    results = []
    for sample in load_samples(samples_dir):
        started = time.perf_counter()
        lines = adapter.recognize(sample.image_bytes)
        elapsed = time.perf_counter() - started
        hypothesis = "\n".join(line.text for line in lines)
        result = character_error_rate(sample.ground_truth, hypothesis, name=sample.name)
        expected = len(sample.text_lines)
        yield sample, lines, result, elapsed, expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=None, help="auto|onnx|paddle|pipe")
    parser.add_argument("--samples", default=None, help="sample directory")
    parser.add_argument("--json", default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    settings = OcrSettings.from_env(
        {"KB_OCR_PROVIDER": "local", **({"KB_OCR_BACKEND": args.backend} if args.backend else {})}
    )
    print(f"adapter  : local (backend={settings.backend})")
    print(f"samples  : {args.samples or 'samples/'}")
    print(f"threshold: {THRESHOLD:.0%} character error rate")
    print("")

    failures: list[str] = []
    results = []
    for sample, lines, result, elapsed, expected in evaluate(args.samples, args.backend):
        results.append(result)
        hypothesis = "\n".join(line.text for line in lines)
        print(
            f"{sample.name}: cer={result.cer:.4f} cer_raw={result.cer_raw:.4f} "
            f"ref={result.ref_chars} edits={result.edit_distance} "
            f"lines={len(lines)}/{expected} {elapsed:.1f}s"
        )
        gt_first = next((ln for ln in sample.text_lines if ln.strip()), "")
        ocr_first = lines[0].text if lines else ""
        print(f"  gt   : {gt_first}")
        print(f"  ocr  : {ocr_first}")
        if result.cer > THRESHOLD:
            failures.append(f"{sample.name}: cer={result.cer:.4f}")

    overall = aggregate(results)
    print(
        f"overall: cer={overall.cer:.4f} cer_raw={overall.cer_raw:.4f} "
        f"ref={overall.ref_chars} edits={overall.edit_distance}"
    )

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "threshold": THRESHOLD,
            "backend": settings.backend,
            "samples": [r.to_dict() for r in results],
            "overall": overall.to_dict(),
        }
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"json written to {out}")

    if failures:
        print("FAIL " + ", ".join(failures))
        return 1
    print(f"PASS all samples within {THRESHOLD:.0%} CER")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
