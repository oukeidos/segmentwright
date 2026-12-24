"""One selective retry for long loops. Never edit normal repetitions in place."""

import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from ...languages import LANGUAGES
else:
    # The offline worker is launched with -I, without the main package installed.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from languages import LANGUAGES
    finally:
        sys.path.pop(0)


@dataclass(frozen=True)
class Transcript:
    text: str
    eos: bool
    timing_error: bool = False


def units(text: str, language: str) -> list[str]:
    if language == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower().replace("’", "'"))
    normalized = unicodedata.normalize("NFKC", text).lower()
    if LANGUAGES[language].spaced:
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized.casefold().replace("’", "'"))
    return [
        chr(ord(c) - 0x60) if language == "ja" and "ァ" <= c <= "ヶ" else c
        for c in normalized
        if unicodedata.category(c)[0] not in "PSZC"
    ]


def peak(text: str, language: str) -> int:
    normalized = (" " if LANGUAGES[language].spaced else "").join(units(text, language))
    # Include the final separator when counting repeated words.
    if LANGUAGES[language].spaced:
        normalized += " "
    return max(
        (len(m[0]) // len(m[1]) for m in re.finditer(r"(.{1,12}?)\1{2,}", normalized)),
        default=0,
    )


def overlap(left, right, language):
    for n in range(min(40, len(left), len(right)), 0, -1):
        if left[-n:] == right[:n] and (
            n >= 2 or (LANGUAGES[language].spaced and len(right[0]) >= 5)
        ):
            return n
    return 0


def internal(words, language):
    """Detect adjacent repeated phrases for diagnostics."""
    for i in range(len(words)):
        for n in range(2 if LANGUAGES[language].spaced else 4, min(30, (len(words) - i) // 2) + 1):
            phrase = words[i : i + n]
            if phrase == words[i + n : i + 2 * n]:
                return True
    return False


def retry_warnings(rows: list[Transcript], index: int, retry: Transcript, language: str):
    old = units(rows[index].text, language)
    new = units(retry.text, language)
    warnings = []
    if not retry.eos:
        warnings.append("length")
    if retry.timing_error:
        warnings.append("timing")
    if not new:
        warnings.append("empty")
    if peak(retry.text, language) >= 10:
        warnings.append("loop")
    left = units(rows[index - 1].text, language) if index else []
    right = units(rows[index + 1].text, language) if index + 1 < len(rows) else []
    for side, before, after in (
        ("left", overlap(left, old, language), overlap(left, new, language)),
        ("right", overlap(old, right, language), overlap(new, right, language)),
    ):
        if after > before:
            warnings.append(f"{side}_overlap_{after}")
    repeated = internal(new, language)
    if repeated and (not LANGUAGES[language].spaced or not internal(old, language)):
        warnings.append("internal_repeat")
    return warnings


def repair(rows: list[Transcript], language: str, decode_retry):
    peaks = [peak(r.text, language) for r in rows]
    indices = [i for i, n in enumerate(peaks) if n >= 10]
    final, audit = rows.copy(), []
    if indices:
        for i, candidate in zip(indices, decode_retry(indices), strict=True):
            warnings = retry_warnings(final, i, candidate, language)
            audit.append(
                dict(
                    chunk=i + 1,
                    old=peaks[i],
                    new=peak(candidate.text, language),
                    candidate=candidate.text,
                    reject=[],
                    warnings=warnings,
                )
            )
            final[i] = candidate
    unresolved = [i + 1 for i, r in enumerate(final) if not r.eos or peak(r.text, language) >= 10]
    return dict(
        raw=[r.text for r in rows],
        texts=[r.text for r in final],
        recovery=audit,
        unresolved=unresolved,
    )
