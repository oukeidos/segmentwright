"""Repair only infeasible imported editor chunks before cutting the source PCM."""

from dataclasses import replace
from itertools import accumulate

from ..speech_syntax import LAYOUTS
from ..transcript import parse_plain_text_transcript
from ..transcript_chunks import TranscriptChunksDocument, TranscriptChunksError


def editor_text(lines: list[str], language: str) -> str:
    """Remove supplied line boundaries without fusing English words."""
    return (" " if language == "en" else "").join(lines)


def reading_rate(mode: str, language: str) -> int:
    if mode == "ja-classic" and language == "ja":
        return 14
    if mode == "speech-syntax" and language in LAYOUTS:
        return 1000 // LAYOUTS[language][1]
    raise ValueError(f"Unsupported editor or language: {mode}, {language}")


def _required_ms(chars: int, rate: int) -> int:
    # A lower bound before the decoder chooses the number and layout of cues.
    return max(500, (chars * 1000 + rate - 1) // rate) if chars else 0


def repair_import(
    document: TranscriptChunksDocument,
    duration_sec: float,
    *,
    mode: str = "ja-classic",
    language: str = "ja",
):
    """Keep as many boundaries as possible. Never cross a gap or an empty middle chunk."""
    chunks = document.chunks
    rate = reading_rate(mode, language)
    texts = [
        editor_text(parse_plain_text_transcript(c.text, allow_empty=True).lines, language)
        for c in chunks
    ]
    starts = [round(max(0, c.start_sec) * 16000) for c in chunks]
    ends = [round(min(c.end_sec, duration_sec) * 16000) for c in chunks]
    required = [_required_ms(len(t), rate) for t in texts]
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
            if language == "en":
                count += max(0, spoken[end] - spoken[start] - 1)
            if span // 16 < _required_ms(count, rate):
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
        raise TranscriptChunksError(
            f"{mode} chunk {chunks[idx].chunk_id} needs at least {required[idx]} ms "
            f"for {len(texts[idx])} characters (500 ms minimum, {rate} CPS). "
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
