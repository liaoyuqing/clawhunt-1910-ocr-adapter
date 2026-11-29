"""Write the fictional sample pages, their ground truth and metadata to disk.

Usage (from the repository root)::

    python scripts/make_samples.py samples

The render is deterministic, so re-running it reproduces the same PNG bytes
and the CER numbers in the report stay valid.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kbocr.samples.render import write_samples  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    out = Path(args[0]) if args else ROOT / "samples"
    written = write_samples(out)
    for path in written:
        print(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    print(f"wrote {len(written)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
