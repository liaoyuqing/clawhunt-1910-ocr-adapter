"""Font discovery for the sample renderer.

The samples ship with a font so the rendering is identical on every machine.
A system font is only a fallback for developers who removed the bundled file.
"""

from __future__ import annotations

import os
from pathlib import Path

BUNDLED = Path(__file__).resolve().parent / "assets" / "fonts" / "DejaVuSansMono.ttf"

FALLBACKS = (
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)


class FontUnavailable(RuntimeError):
    """No usable TrueType font was found."""


def candidate_fonts(explicit: str | None = None) -> list[str]:
    """Fonts to try, bundled copy first for reproducibility."""

    out: list[str] = []
    if explicit:
        out.append(explicit)
    out.append(str(BUNDLED))
    out.extend(FALLBACKS)
    return out


def resolve_font_path(explicit: str | None = None) -> str:
    """Return the first available font path, or raise listing what was tried."""

    tried = candidate_fonts(explicit)
    for path in tried:
        if os.path.exists(path):
            return path
    raise FontUnavailable("no usable TrueType font found; tried: " + ", ".join(tried))


def font_source() -> str:
    """``bundled`` or the absolute path, for the CER report."""

    path = resolve_font_path()
    return "bundled" if path == str(BUNDLED) else path
