"""Shared local speech and syntax editor."""

from ..languages import LANGUAGES

# Each pair gives maximum displayed characters per line, including dialogue
# markers, and minimum milliseconds per original character, including spaces.
LAYOUTS = {code: (p.width, p.ms_per_character) for code, p in LANGUAGES.items()}
