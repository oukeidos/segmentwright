"""Shared source language policy. Isolated workers need only the standard library.

Spacing describes word alignment and how supplied line boundaries are joined.
It must never be used to strip spaces inside a transcript.
"""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    spaced: bool
    width: int
    ms_per_character: int
    pack: str


# Two-line source subtitle profiles. Width includes speaker markers.
# Reading time and display width are independent of the aligner's token units.
_PROFILES = (
    Language("ja", "Japanese", False, 16, 100, "ja_gsd"),
    Language("en", "English", True, 42, 50, "en_ewt"),
    Language("ko", "Korean", True, 16, 83, "ko_kaist"),
    Language("zh", "Mandarin Chinese", False, 16, 100, "zh_gsdsimp"),
    Language("de", "German", True, 42, 50, "de_gsd"),
    Language("fr", "French", True, 42, 50, "fr_gsd"),
    Language("es", "Spanish", True, 42, 50, "es_ancora"),
    Language("it", "Italian", True, 42, 50, "it_parlamint"),
    Language("pt", "Portuguese", True, 42, 50, "pt_bosque"),
    Language("nl", "Dutch", True, 42, 50, "nl_alpino"),
)
LANGUAGES = {language.code: language for language in _PROFILES}
CODES = tuple(LANGUAGES)


def join_text(lines: Iterable[str], language: str) -> str:
    return (" " if LANGUAGES[language].spaced else "").join(lines)
