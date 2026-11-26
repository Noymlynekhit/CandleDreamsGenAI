"""Cross-platform font lookup (Linux/Colab, Windows, macOS).

The re-typesetting editor and the toy-data script need a few open fonts. On Linux
they live under /usr/share/fonts. Elsewhere we fall back to (1) the DejaVu fonts
that ship inside matplotlib, which work on every OS, and (2) Windows fonts that are
metric-compatible with Liberation (Courier New ~ Liberation Mono, Arial ~ Liberation
Sans). The resolved file name is recorded in every sample's params, so a dataset
always says which font was used.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_WIN = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

# logical name -> candidate files, in preference order
_CANDIDATES: dict[str, tuple[str, ...]] = {
    "DejaVuSansMono": ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "@mpl/DejaVuSansMono.ttf"),
    "DejaVuSans": ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "@mpl/DejaVuSans.ttf"),
    "LiberationMono": ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                       str(_WIN / "cour.ttf"), "/Library/Fonts/Courier New.ttf"),
    "LiberationSans": ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                       str(_WIN / "arial.ttf"), "/Library/Fonts/Arial.ttf"),
}

DEFAULT_TRADITIONAL = ("DejaVuSansMono", "DejaVuSans", "LiberationMono", "LiberationSans")


def _mpl_dir() -> Path | None:
    try:
        import matplotlib

        return Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    except ImportError:
        return None


@lru_cache(maxsize=None)
def find_font(name_or_path: str) -> str | None:
    """Resolve a logical font name (see _CANDIDATES) or a literal path to an existing file."""
    if Path(name_or_path).is_file():
        return str(Path(name_or_path))
    cands = _CANDIDATES.get(name_or_path)
    if cands is None:  # a literal path that does not exist here: try its logical name (file stem)
        stem = Path(name_or_path).stem.replace("-Regular", "")
        cands = _CANDIDATES.get(stem, ())
    mpl = _mpl_dir()
    for c in cands:
        p = (mpl / c[len("@mpl/"):]) if c.startswith("@mpl/") and mpl else Path(c)
        if p.is_file():
            return str(p)
    return None


def resolve_fonts(names: tuple[str, ...] = DEFAULT_TRADITIONAL) -> tuple[str, ...]:
    """All resolvable fonts, de-duplicated, in order."""
    out: list[str] = []
    for n in names:
        p = find_font(n)
        if p and p not in out:
            out.append(p)
    return tuple(out)
