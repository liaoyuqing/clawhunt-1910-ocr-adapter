"""Read the sample pages from disk, with no rendering involved.

The evaluation must measure exactly the files a reviewer can see in the
repository.  Rendering the pages in memory first would make the CER number
depend on this machine's font, so every consumer - the script, the tests and
a reviewer comparing two clones - reads the committed PNGs instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SAMPLES_DIR = REPO_ROOT / "samples"


class DatasetError(RuntimeError):
    """The sample directory is missing a page, its transcript or its metadata."""


def samples_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Directory holding the committed samples, overridable for a moved copy."""

    raw = explicit if explicit is not None else os.environ.get("KB_OCR_SAMPLES_DIR")
    return Path(raw).resolve() if raw else DEFAULT_SAMPLES_DIR


@dataclass(frozen=True)
class Sample:
    """One committed sample page, its transcript and its sidecar metadata."""

    name: str
    image_path: Path
    gt_path: Path
    meta_path: Path

    @property
    def image_bytes(self) -> bytes:
        return self.image_path.read_bytes()

    @property
    def ground_truth(self) -> str:
        return self.gt_path.read_text(encoding="utf-8")

    @property
    def meta(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for line in self.meta_path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key:
                out[key.strip()] = value.strip()
        return out

    @property
    def dpi(self) -> int:
        return int(float(self.meta.get("dpi", "200")))

    @property
    def is_scanned(self) -> bool:
        return self.meta.get("is_scanned", "true").lower() == "true"

    @property
    def text_lines(self) -> list[str]:
        return [line for line in self.ground_truth.splitlines() if line.strip()]


def load_samples(directory: str | os.PathLike[str] | None = None) -> list[Sample]:
    """Every sample page in ``directory``, sorted by name.

    A missing transcript or metadata file is an error, not a silent skip: a
    sample without ground truth cannot contribute to a CER number.
    """

    base = samples_dir(directory)
    if not base.is_dir():
        raise DatasetError(
            f"sample directory {base} does not exist; run"
            " python scripts/make_samples.py samples and commit the result"
        )
    samples: list[Sample] = []
    for png in sorted(base.glob("*.png")):
        gt = png.with_suffix(".gt.txt")
        meta = png.with_suffix(".meta.txt")
        missing = [p.name for p in (gt, meta) if not p.is_file()]
        if missing:
            raise DatasetError(
                f"{png.name} has no transcript/metadata: missing {', '.join(missing)}"
            )
        samples.append(Sample(name=png.stem, image_path=png, gt_path=gt, meta_path=meta))
    if not samples:
        raise DatasetError(f"no .png sample pages found in {base}")
    return samples
