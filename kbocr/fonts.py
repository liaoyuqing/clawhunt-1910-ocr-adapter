"""Font discovery for the sample renderer.

The samples ship with their fonts so the rendering is identical on every
machine.  A system font is only a fallback for developers who removed the
bundled files.

The body face is a serif, deliberately different from the monospaced face the
page titles use and from the sans face a document author would normally pick:
a recogniser tuned to one typeface should not get a free pass.
"""

from __future__ import annotations

import os
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets" / "fonts"

BUNDLED_BODY = ASSETS / "DejaVuSerif.ttf"
BUNDLED_BODY_BOLD = ASSETS / "DejaVuSerif-Bold.ttf"
BUNDLED_TITLE = ASSETS / "DejaVuSansMono.ttf"
BUNDLED = BUNDLED_TITLE  # kept for callers that only want one font

FALLBACKS = (
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Times.ttc",
)


class FontUnavailable(RuntimeError):
    """No usable TrueType font was found."""


def candidate_fonts(explicit: str | None = None, *, bundled: Path = BUNDLED_BODY) -> list[str]:
    """Fonts to try, bundled copy first for reproducibility."""

    out: list[str] = []
    if explicit:
        out.append(explicit)
    out.append(str(bundled))
    out.extend(FALLBACKS)
    return out


def resolve_font_path(explicit: str | None = None, *, body: bool = True) -> str:
    """Return the first available font path, or raise listing what was tried."""

    bundled = BUNDLED_BODY if body else BUNDLED_TITLE
    tried = candidate_fonts(explicit, bundled=bundled)
    for path in tried:
        if os.path.exists(path):
            return path
    raise FontUnavailable("no usable TrueType font found; tried: " + ", ".join(tried))


def font_source() -> str:
    """``bundled`` or the absolute path, for the CER report."""

    body = resolve_font_path()
    title = resolve_font_path(body=False)
    body_kind = "bundled" if body == str(BUNDLED_BODY) else body
    title_kind = "bundled" if title == str(BUNDLED_TITLE) else title
    return f"body={body_kind} title={title_kind}"
