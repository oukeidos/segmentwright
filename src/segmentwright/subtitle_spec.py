"""Display constraints for the shared editor. These never tune speech analysis."""

from __future__ import annotations

from decimal import Decimal
from math import ceil
from typing import NamedTuple

from .languages import LANGUAGES
from .speech_syntax import LAYOUTS

SUBTITLE_STYLES = ("standard", "compact")
MIN_CUE_MS = 500
MAX_CUE_MS = 7000
COMPACT_MAX_CUE_MS = 4000


class Layout(NamedTuple):
    standard: int
    ms_per_char: int
    max_lines: int = 2
    min_ms: int = MIN_CUE_MS
    max_ms: int = MAX_CUE_MS
    strict_cps: bool = False

    def widths(self) -> tuple[str]:
        return (f"{self.standard}x{self.max_lines}",)


def _duration(value: float | None, default: int, name: str) -> int:
    if value is None:
        return default
    seconds = Decimal(str(value))
    if not seconds.is_finite() or not Decimal("0.001") <= seconds <= 60 or seconds * 1000 % 1:
        raise ValueError(f"--{name}-cue-duration must be 0.001 to 60 seconds in whole milliseconds")
    return int(seconds * 1000)


def subtitle_style(options) -> str:
    style = getattr(options, "subtitle_style", None)
    if style is None:
        return "standard"
    if style not in SUBTITLE_STYLES:
        raise ValueError(f"Unknown --subtitle-style: {style}")
    return style


def resolve_spec(language: str, options=None) -> Layout:
    """Resolve flags only after we know the source language, including JSON imports."""
    if language not in LAYOUTS:
        raise ValueError(f"Unsupported speech language: {language}")
    # Apply the style before explicit flags. Only display constraints change.
    width, ms = LAYOUTS[language]
    lines, maximum = 2, MAX_CUE_MS
    if subtitle_style(options) == "compact":
        width = LANGUAGES[language].compact_width
        lines, maximum = 1, COMPACT_MAX_CUE_MS
    if (columns := getattr(options, "max_chars_per_line", None)) is not None:
        width = columns
    if type(width) is not int or not 1 <= width <= 255:
        raise ValueError("--max-chars-per-line must be between 1 and 255")
    if (count := getattr(options, "max_lines", None)) is not None:
        lines = count
    if type(lines) is not int or lines not in (1, 2):
        raise ValueError("--max-lines must be 1 or 2")
    if (cps := getattr(options, "max_cps", None)) is not None:
        if not 0.1 <= cps <= 1000:
            raise ValueError("--max-cps must be between 0.1 and 1000")
        # A fractional millisecond must never silently exceed a strict CPS limit.
        ms = ceil(Decimal(1000) / Decimal(str(cps)))
    low = _duration(getattr(options, "min_cue_duration", None), MIN_CUE_MS, "min")
    high = _duration(getattr(options, "max_cue_duration", None), maximum, "max")
    if low > high:
        raise ValueError("--min-cue-duration cannot exceed --max-cue-duration")
    return Layout(width, ms, lines, low, high, getattr(options, "strict_cps", False))
