"""Decoding, deskew, denoise and binarisation of page images.

Creating a clean, upright bitmap is what makes the difference between a
recogniser that reads a scan and one that reads noise.  Nothing here talks
to the network and every step is a plain array operation.
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


class ImageDecodeError(ValueError):
    """The supplied bytes are not a readable raster image."""


def decode_image(image_bytes: bytes) -> Image.Image:
    """Decode bytes into an RGB image, applying the EXIF orientation tag."""

    if not image_bytes:
        raise ImageDecodeError("empty image payload")
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:  # pragma: no cover - message depends on decoder
        raise ImageDecodeError(f"unable to decode image: {exc}") from exc
    return ImageOps.exif_transpose(img).convert("RGB")


def to_gray(img: Image.Image) -> np.ndarray:
    """Convert an image to a float32 luminance array in 0..255."""

    return np.asarray(img.convert("L"), dtype=np.float32)


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """Local mean through an integral image (summed-area table)."""

    h, w = arr.shape
    integral = np.pad(arr, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - radius, 0, h)
    y1 = np.clip(ys + radius + 1, 0, h)
    x0 = np.clip(xs - radius, 0, w)
    x1 = np.clip(xs + radius + 1, 0, w)
    total = (
        integral[np.ix_(y1, x1)]
        - integral[np.ix_(y0, x1)]
        - integral[np.ix_(y1, x0)]
        + integral[np.ix_(y0, x0)]
    )
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float32)
    return total / np.maximum(area, 1.0)


def binarize(gray: np.ndarray, *, radius: int = 40, ink_ratio: float = 0.70) -> np.ndarray:
    """Background-normalised binarisation; ``True`` marks ink.

    Dividing by the local mean first removes illumination falloff and scanner
    vignetting, so a dark corner is not mistaken for ink.
    """

    background = _box_mean(gray, radius)
    ratio = gray / np.maximum(background, 1.0)
    return ratio < ink_ratio


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ranges of consecutive True values in a 1-D mask."""

    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


@dataclass(frozen=True)
class Component:
    """A rectangular ink region inside a page image."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def drop_rule_lines(ink: np.ndarray, *, min_fraction: float = 0.30) -> np.ndarray:
    """Erase long horizontal and vertical rules left by table grids.

    A run of ink spanning a large share of the page cannot be a letter stroke,
    so the whole band (plus a pixel of slack for anti-aliasing) is cleared.
    """

    h, w = ink.shape
    cleaned = ink.copy()

    row_counts = ink.sum(axis=1)
    for start, end in _runs(row_counts > max(24, int(w * min_fraction))):
        cleaned[max(0, start - 1) : min(h, end + 1), :] = False

    col_counts = cleaned.sum(axis=0)
    for start, end in _runs(col_counts > max(24, int(h * min_fraction))):
        cleaned[:, max(0, start - 1) : min(w, end + 1)] = False

    return cleaned


def despeckle(ink: np.ndarray, *, min_pixels: int = 5) -> np.ndarray:
    """Drop connected blobs smaller than ``min_pixels`` (scan dust)."""

    h, w = ink.shape
    seen = np.zeros_like(ink, dtype=bool)
    out = ink.copy()
    ys, xs = np.nonzero(ink)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if seen[y, x]:
            continue
        queue = deque([(y, x)])
        seen[y, x] = True
        pixels: list[tuple[int, int]] = []
        while queue:
            cy, cx = queue.popleft()
            pixels.append((cy, cx))
            for ny in (cy - 1, cy, cy + 1):
                if ny < 0 or ny >= h:
                    continue
                for nx in (cx - 1, cx, cx + 1):
                    if nx < 0 or nx >= w or seen[ny, nx] or not ink[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        if len(pixels) < min_pixels:
            for py, px in pixels:
                out[py, px] = False
    return out


def rotate_ink(ink: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a boolean ink mask around its centre."""

    if abs(angle) < 1e-9:
        return ink
    img = Image.fromarray((ink.astype(np.uint8)) * 255)
    rotated = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
    return np.asarray(rotated, dtype=np.float32) > 127


def estimate_skew(
    gray: np.ndarray, *, max_angle: float = 4.0, step: float = 0.25, downscale: int = 2
) -> float:
    """Skew in degrees; the angle that straightens the page when applied.

    A straight line of text produces sharp peaks in the horizontal ink
    projection; when the page is tilted those peaks smear.  The angle that
    maximises the variance of the row sums is therefore the one that
    straightens the page.  Cheap, deterministic, no Hough transform needed.
    """

    small = gray[::downscale, ::downscale].astype(np.float32)
    ink = binarize(small).astype(np.float32)
    if ink.mean() < 1e-4:
        return 0.0

    best_angle = 0.0
    best_score = -1.0
    steps = int(round((2 * max_angle) / step)) + 1
    for index in range(steps):
        angle = -max_angle + index * step
        projection = rotate_ink(ink, angle).sum(axis=1)
        score = float(np.var(projection))
        if score > best_score:
            best_score = score
            best_angle = angle
    return round(best_angle, 2)


def deskew(img: Image.Image, *, max_angle: float = 4.0, min_angle: float = 0.3) -> tuple[Image.Image, float]:
    """Straighten a tilted scan; returns the image and the angle applied."""

    angle = estimate_skew(to_gray(img), max_angle=max_angle)
    if abs(angle) < min_angle:
        return img, 0.0
    straight = img.rotate(angle, resample=Image.BICUBIC, fillcolor=252, expand=False)
    return straight, angle


def denoise(img: Image.Image, *, size: int = 1) -> Image.Image:
    """Median filter for scanner speckle; ``size<=1`` is a no-op."""

    if size <= 1:
        return img
    return img.filter(ImageFilter.MedianFilter(size))


def preprocess(
    img: Image.Image, *, deskew_page: bool = True, denoise_size: int = 1
) -> tuple[Image.Image, float]:
    """Denoise then straighten; returns the image and the skew that was fixed."""

    out = denoise(img, size=denoise_size)
    if not deskew_page:
        return out, 0.0
    return deskew(out)
