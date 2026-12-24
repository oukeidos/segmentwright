"""Repair only infeasible imported editor chunks before cutting the source PCM."""

from dataclasses import replace
from fractions import Fraction
from itertools import accumulate
from math import ceil

from ..languages import LANGUAGES, join_text
from ..speech_syntax import LAYOUTS
from ..subtitle_spec import Layout
from ..transcript import parse_plain_text_transcript
from ..transcript_chunks import TranscriptChunksDocument, TranscriptChunksError


def editor_text(lines: list[str], language: str) -> str:
    """Join source lines without altering internal whitespace."""
    return join_text(lines, language)


def reading_rate(
    mode: str, language: str, relaxation: dict | None = None, *, spec: Layout | None = None
) -> Fraction:
    """Keep exact character time even for layouts with a fractional CPS limit."""
    if mode == "ja-classic" and language == "ja" and relaxation is None:
        return Fraction(14)
    if mode == "speech-syntax" and language in LAYOUTS:
        ms = spec.ms_per_char if spec else LAYOUTS[language][1]
        if relaxation is not None:
            if spec and spec.strict_cps:
                raise ValueError("Strict CPS cannot be relaxed")
            applied = relaxation.get("applied_ms_per_character")
            if (
                relaxation.get("standard_ms_per_character") != ms
                or type(applied) is not int
                or not 0 < applied < ms
            ):
                raise ValueError("Invalid speech reading time relaxation")
            ms = applied
        return Fraction(1000, ms)
    raise ValueError(f"Unsupported editor or language: {mode}, {language}")


def required_ms(chars: int, rate: Fraction, minimum: int = 500) -> int:
    # A lower bound before the decoder chooses the number and layout of cues.
    return max(minimum, ceil(chars * 1000 / rate)) if chars else 0


def repair_import(
    document: TranscriptChunksDocument,
    duration_sec: float,
    *,
    mode: str = "ja-classic",
    language: str = "ja",
):
    """Keep as many boundaries as possible. Never cross a gap or an empty middle chunk."""
    chunks = document.chunks
    # Keep audio chunks and speaker observations independent of display overrides.
    rate = reading_rate(mode, language)

    def minimum(chars):
        if mode == "speech-syntax":
            # Even the fastest reading rate still needs 500 ms per two-line
            # screen. This import check precedes all speaker decisions.
            capacity = 2 * LAYOUTS[language][0]
            return 500 * ((chars + capacity - 1) // capacity)
        return required_ms(chars, rate)

    texts = [
        editor_text(parse_plain_text_transcript(c.text, allow_empty=True).lines, language)
        for c in chunks
    ]
    starts = [round(max(0, c.start_sec) * 16000) for c in chunks]
    ends = [round(min(c.end_sec, duration_sec) * 16000) for c in chunks]
    required = [minimum(len(t)) for t in texts]
    bad = [
        bool(t) and (end - start) // 16 < need
        for t, start, end, need in zip(texts, starts, ends, required, strict=True)
    ]
    if not any(bad):
        return document, []

    # Lexicographic costs: removed boundaries, empty neighbors consumed, joined PCM length.
    # A locally shortest merge can strand a later short chunk, so retain feasible prefixes.
    chars = list(accumulate(map(len, texts), initial=0))
    spoken = list(accumulate(map(bool, texts), initial=0))
    failures = list(accumulate(bad, initial=0))
    best = {0: (0, 0, 0)}
    previous = {}
    for end in range(1, len(chunks) + 1):
        last = end - 1
        for start in range(last, -1, -1):
            removed = last - start
            if removed:
                if abs(starts[start + 1] - ends[start]) > 800:  # Import tolerance is 50 ms.
                    break
                if removed > 1 and not texts[start + 1]:
                    break
                if end in best and removed > best[end][0]:
                    break
                if failures[end] == failures[start]:
                    continue
            if start not in best:
                continue
            span = ends[last] - starts[start]
            count = chars[end] - chars[start]
            if LANGUAGES[language].spaced:
                count += max(0, spoken[end] - spoken[start] - 1)
            if span // 16 < minimum(count):
                continue
            cuts, blanks, length = best[start]
            cost = (
                cuts + removed,
                blanks + int(removed > 0 and (not texts[start] or not texts[last])),
                length + (span if removed else 0),
            )
            if end not in best or cost < best[end]:
                best[end] = cost
                previous[end] = start

    if len(chunks) not in best:
        idx = next(i for i in range(max(best), len(chunks)) if bad[i])
        unit = f", {rate} CPS" if mode == "ja-classic" else " per cue"
        raise TranscriptChunksError(
            f"{mode} chunk {chunks[idx].chunk_id} needs at least {required[idx]} ms "
            f"for {len(texts[idx])} characters (500 ms minimum{unit}). "
            "No feasible contiguous neighbor. Check the transcript or use --segmentation llm."
        )

    end = len(chunks)
    output, merges = [], []
    while end:
        start = previous[end]
        chunk = chunks[start]
        if end > start + 1:
            sources = [
                dict(
                    id=chunks[i].chunk_id,
                    start=chunks[i].start_sec,
                    end=chunks[i].end_sec,
                    characters=len(texts[i]),
                    required_ms=required[i],
                    infeasible=bad[i],
                )
                for i in range(start, end)
            ]
            merges.append(dict(id=chunk.chunk_id, sources=sources))
            chunk = replace(
                chunk,
                end_sec=chunks[end - 1].end_sec,
                text="\n".join(texts[start:end]),
                source="integrated_import" if mode == "ja-classic" else "speech-syntax_import",
                metadata={"sources": sources},
                notes=None,
                confidence=None,
                extra={},
            )
        output.append(chunk)
        end = start
    return replace(document, chunks=output[::-1]), merges[::-1]
