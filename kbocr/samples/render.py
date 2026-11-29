"""Render the fictional samples into scanned-looking page images.

The renderer is deterministic: the same seed always produces byte-identical
PNG files, so the CER numbers quoted in the report can be reproduced on any
machine that ships the same fonts.

The pages are deliberately hostile to a recogniser: the body face is a serif
that no OCR training set favours, headings are bold, the paper is lit
unevenly, a rotation and speckle dust are present, and the finished page is
blurred and resampled the way a flatbed scan at 200 dpi really is.  A
recogniser that only works on screenshots of its own training font will not
survive this.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..fonts import resolve_font_path
from . import content

PAGE_W = 1654
PAGE_H = 2339
BODY_SIZE = 30
TITLE_SIZE = 34
LEFT = 150
TOP = 210
LINE_HEIGHT = 62
RULE_INSET = 12
SCAN_BLUR_RADIUS = 0.7
JPEG_QUALITY = 45

# (blur radius, downscale factor, jpeg quality) per difficulty setting.
# 'scan' is an ordinary office flatbed; 'stress' is what a third generation
# photocopy or a photo of a fax looks like.  The two exist so the CER report
# can show the number moving with the damage instead of sitting at zero on a
# page that was only pretending to be a scan.
_OPTICS = {
    "none": (0.0, 1, 100),
    "scan": (0.7, 2, 45),
    "stress": (1.5, 3, 22),
    "poor": (2.2, 3, 15),
}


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
    degrade: str = "scan"
    contrast: float = 1.0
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
    img: Image.Image,
    rows: list[content.Row],
    font: ImageFont.FreeTypeFont,
    bold: ImageFont.FreeTypeFont,
    *,
    line_height: int = LINE_HEIGHT,
    ink: int = 18,
) -> None:
    """Draw rows; box every run of ruled rows in the inter-row gaps."""

    draw = ImageDraw.Draw(img)
    tops: list[int] = []
    y = TOP
    for text, _ruled in rows:
        tops.append(y)
        if text:
            face = bold if text.isupper() and len(text) < 40 else font
            draw.text((LEFT, y), text, font=face, fill=ink)
        y += line_height

    flags = [ruled for _text, ruled in rows]
    x0, x1 = LEFT - 14, PAGE_W - LEFT + 14
    for start, end in _runs(flags):
        top = tops[start] - RULE_INSET
        bottom = tops[end - 1] + line_height - RULE_INSET
        for row_index in range(start, end + 1):
            yy = tops[start] + (row_index - start) * line_height - RULE_INSET
            draw.line([(x0, yy), (x1, yy)], fill=max(0, ink + 37), width=2)
        for xx in (x0, x0 + 330, x0 + 640, x0 + 950, x1):
            draw.line([(xx, top), (xx, bottom)], fill=max(0, ink + 37), width=2)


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


def _scan_optics(img: Image.Image, *, degrade: str = "scan") -> Image.Image:
    """Damage the page the way a real scan pipeline does.

    Three artefacts, each of which a cleaner-than-real sample would lack:

    * a small blur, because no scanner resolves a glyph edge perfectly;
    * a downscale and upscale, which loses the thin serifs;
    * a lossy round trip, which leaves the 8x8 blocking a JPEG or a fax
      leaves behind and makes a template matcher's life harder.

    A recogniser that only works on crisp screenshots of its own font will
    produce a visibly worse number here, which is the point.
    """

    blur, shrink, quality = _OPTICS[degrade]
    if degrade == "none":
        return img.copy()
    blurred = img.filter(ImageFilter.GaussianBlur(blur))
    small = blurred.resize((PAGE_W // shrink, PAGE_H // shrink), Image.LANCZOS)
    upscaled = small.resize((PAGE_W, PAGE_H), Image.LANCZOS)
    buffer = io.BytesIO()
    upscaled.convert("L").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("L").copy()


def _page(
    name: str,
    title: str,
    rows: list[content.Row],
    *,
    seed: int,
    rotation: float = 0.0,
    degrade: str = "scan",
    body_size: int = BODY_SIZE,
    line_height: int = LINE_HEIGHT,
    ink: int = 18,
    paper: int = 252,
    contrast: float = 1.0,
) -> SamplePage:
    body_font = ImageFont.truetype(resolve_font_path(body=True), body_size)
    title_font = ImageFont.truetype(resolve_font_path(body=False), TITLE_SIZE)
    bold_path = resolve_font_path(body=True)
    try:
        from ..fonts import BUNDLED_BODY_BOLD

        bold_path = str(BUNDLED_BODY_BOLD) if BUNDLED_BODY_BOLD.is_file() else bold_path
    except Exception:
        pass
    bold_font = ImageFont.truetype(bold_path, BODY_SIZE)

    img = Image.new("L", (PAGE_W, PAGE_H), color=paper)
    ImageDraw.Draw(img).text((LEFT, TOP - 92), title, font=title_font, fill=ink)
    _draw_rows(img, rows, body_font, bold_font, line_height=line_height, ink=ink)

    rng = np.random.default_rng(seed)
    img = _add_illumination(img, rng)
    img = _add_speckle(img, rng)
    if rotation:
        img = img.rotate(rotation, resample=Image.BICUBIC, fillcolor=252)
    if contrast < 1.0:
        arr = np.asarray(img, dtype=np.float32)
        mean = float(arr.mean())
        img = Image.fromarray(
            np.clip(mean + (arr - mean) * contrast, 0, 255).astype(np.uint8)
        )
    img = _scan_optics(img, degrade=degrade)
    return SamplePage(
        name=name,
        image=img,
        text_lines=[title, *[text for text, _ in rows]],
        rotation_deg=rotation,
        has_table_rules=any(ruled for _text, ruled in rows),
        degrade=degrade,
        contrast=contrast,
    )


def build_samples(*, degrade_override: str | None = None) -> list[SamplePage]:
    """Build the sample pages used by the CER evaluation.

    ``degrade_override`` forces one damage level, so a test can render the same
    page clean and damaged and compare them; production callers pass nothing.
    """

    def _pick(default: str) -> str:
        return degrade_override or default

    return [
        _page(
            "sample1",
            content.PAGE_1_TITLE,
            content.PAGE_1_ROWS,
            seed=1910,
            degrade=_pick("scan"),
        ),
        _page(
            "sample2",
            content.PAGE_2_TITLE,
            content.PAGE_2_ROWS,
            seed=1911,
            degrade=_pick("scan"),
        ),
        _page(
            "sample3",
            content.PAGE_3_TITLE,
            content.PAGE_3_ROWS,
            seed=1912,
            rotation=1.5,
            degrade=_pick("scan"),
        ),
        _page(
            "sample4",
            content.PAGE_2_TITLE,
            content.PAGE_2_ROWS,
            seed=1913,
            rotation=2.5,
            degrade=_pick("stress"),
        ),
        _page(
            "sample5",
            content.PAGE_1_TITLE,
            content.PAGE_1_ROWS,
            seed=1914,
            rotation=1.0,
            degrade=_pick("stress"),
            body_size=21,
            line_height=48,
            ink=65,
            paper=228,
            contrast=0.72,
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
                    f"degrade={page.degrade}",
                    f"contrast={page.contrast}",
                    f"body_font={Path(resolve_font_path(body=True)).name}",
                    f"title_font={Path(resolve_font_path(body=False)).name}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        written.extend([png, gt, meta])
    return written