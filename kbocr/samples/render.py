"""Render the fictional samples into scanned-looking page images.

The renderer is deterministic: the same seed always produces byte-identical
PNG files, so the CER numbers quoted in the report can be reproduced on any
machine that ships the same font.  It adds the artefacts a real scan carries -
a slight rotation, uneven illumination and speckle noise - so the recogniser
is exercised on something other than a clean PDF.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..fonts import resolve_font_path
from . import content

PAGE_W = 1654
PAGE_H = 2339
BODY_SIZE = 30
TITLE_SIZE = 36
LEFT = 150
TOP = 210
LINE_HEIGHT = 62
RULE_INSET = 12


@dataclass
class SamplePage:
    """One rendered page plus the ground truth a reviewer can check."""

    name: str
    image: Image.Image
    text_lines: list[str]
    dpi: int = 200
    rotation_deg: float = 0.0
    has_table_rules: bool = False
    is_scanned: bool = True
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def gt_text(self) -> str:
        return "\n".join(self.text_lines)

    def png_bytes(self) -> bytes:
        """PNG encoding carrying the page dpi, as a scanner would emit."""

        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG", dpi=(self.dpi, self.dpi))
        return buffer.getvalue()

    @property
    def gt_chars(self) -> int:
        """Ground-truth length without whitespace, used by the CER report."""

        return len("".join("".join(self.text_lines).split()))


def _page_base() -> Image.Image:
    return Image.new("L", (PAGE_W, PAGE_H), color=252)


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive True values."""

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def _draw_rows(
    img: Image.Image, rows: list[content.Row], font: ImageFont.FreeTypeFont
) -> None:
    """Draw rows; box every run of ruled rows in the inter-row gaps."""

    draw = ImageDraw.Draw(img)
    tops: list[int] = []
    y = TOP
    for text, _ruled in rows:
        tops.append(y)
        if text:
            draw.text((LEFT, y), text, font=font, fill=18)
        y += LINE_HEIGHT

    flags = [ruled for _text, ruled in rows]
    x0, x1 = LEFT - 14, PAGE_W - LEFT + 14
    for start, end in _runs(flags):
        top = tops[start] - RULE_INSET
        bottom = tops[end - 1] + LINE_HEIGHT - RULE_INSET
        for row_index in range(start, end + 1):
            yy = tops[start] + (row_index - start) * LINE_HEIGHT - RULE_INSET
            draw.line([(x0, yy), (x1, yy)], fill=55, width=2)
        for xx in (x0, x0 + 330, x0 + 640, x0 + 950, x1):
            draw.line([(xx, top), (xx, bottom)], fill=55, width=2)


def _add_illumination(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Multiply by a smooth gradient so the page is not uniformly lit."""

    yy = np.linspace(0.0, 1.0, PAGE_H)[:, None]
    xx = np.linspace(0.0, 1.0, PAGE_W)[None, :]
    grad = 1.0 - 0.09 * yy - 0.05 * xx
    arr = np.asarray(img, dtype=np.float32) * grad
    arr += rng.normal(0.0, 1.4, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _add_speckle(img: Image.Image, rng: np.random.Generator, count: int = 240) -> Image.Image:
    """Sprinkle isolated dark dots, as a dusty scanner produces."""

    draw = ImageDraw.Draw(img)
    xs = rng.integers(0, PAGE_W, count)
    ys = rng.integers(0, PAGE_H, count)
    for x, y in zip(xs.tolist(), ys.tolist()):
        draw.point((x, y), fill=90)
    return img


def _page(
    name: str,
    title: str,
    rows: list[content.Row],
    *,
    seed: int,
    rotation: float = 0.0,
) -> SamplePage:
    font_path = resolve_font_path()
    title_font = ImageFont.truetype(font_path, TITLE_SIZE)
    body_font = ImageFont.truetype(font_path, BODY_SIZE)

    img = _page_base()
    ImageDraw.Draw(img).text((LEFT, TOP - 96), title, font=title_font, fill=10)
    _draw_rows(img, rows, body_font)

    rng = np.random.default_rng(seed)
    img = _add_illumination(img, rng)
    img = _add_speckle(img, rng)
    if rotation:
        img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=252)
    return SamplePage(
        name=name,
        image=img,
        text_lines=[title, *[text for text, _ in rows]],
        rotation_deg=rotation,
        has_table_rules=any(ruled for _text, ruled in rows),
    )


def build_samples() -> list[SamplePage]:
    """Build the three sample pages used by the CER evaluation."""

    return [
        _page(
            "sample1",
            content.PAGE_1_TITLE,
            content.PAGE_1_ROWS,
            seed=1910,
        ),
        _page(
            "sample2",
            content.PAGE_2_TITLE,
            content.PAGE_2_ROWS,
            seed=1911,
        ),
        _page(
            "sample3",
            content.PAGE_3_TITLE,
            content.PAGE_3_ROWS,
            seed=1912,
            rotation=1.5,
        ),
    ]


def write_samples(directory: str | Path) -> list[Path]:
    """Write PNG files, ground-truth text and sidecar metadata to disk."""

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for page in build_samples():
        png = out / f"{page.name}.png"
        png.write_bytes(page.png_bytes())
        gt = out / f"{page.name}.gt.txt"
        gt.write_text(page.gt_text + "\n", encoding="utf-8")
        meta = out / f"{page.name}.meta.txt"
        meta.write_text(
            "\n".join(
                [
                    f"name={page.name}",
                    f"dpi={page.dpi}",
                    f"is_scanned={str(page.is_scanned).lower()}",
                    f"rotation_deg={page.rotation_deg}",
                    f"has_table_rules={str(page.has_table_rules).lower()}",
                    f"text_lines={len(page.text_lines)}",
                    f"gt_chars={page.gt_chars}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        written.extend([png, gt, meta])
    return written
