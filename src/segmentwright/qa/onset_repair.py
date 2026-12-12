"""Move an early subtitle onset only when the first alignment unit spans a pause."""

from dataclasses import dataclass, replace
from math import isfinite

from ..aligners.base import LineSpan
from ..vad.base import VadSegment


@dataclass(frozen=True)
class OnsetCorrection:
    cue_number: int
    before_start_sec: float
    after_start_sec: float
    first_unit_end_sec: float


def _ms(seconds: float) -> int:
    # Use the same rounding as SRT output, including at threshold boundaries.
    return round(seconds * 1000)


def _confirmed_onset(
    line: LineSpan, previous: LineSpan | None, speech: list[tuple[int, int]]
) -> int | None:
    if len(line.token_spans) < 2 or len(speech) not in (1, 2):
        return None
    first = line.token_spans[0]
    if not isfinite(first.start_sec) or not isfinite(first.end_sec):
        return None
    start, end = _ms(line.start_sec), _ms(line.end_sec)
    unit_start, unit_end = _ms(first.start_sec), _ms(first.end_sec)
    if abs(unit_start - start) > 50 or unit_end - unit_start < 500 or end - unit_end <= 1:
        return None

    # The later speech must contain the end of the first unit and cover the
    # subtitle through (or close to) its end. A short separate first word is kept.
    onset, stop = speech[-1]
    if not onset <= unit_end < stop or onset - start < 400:
        return None
    if min(end, stop) - onset < 500 or end - stop > 250:
        return None

    if len(speech) == 2:
        # Only discount earlier speech that mostly belongs to the preceding cue.
        early_start, early_end = speech[0]
        if previous is None or start - _ms(previous.end_sec) > 50 or onset - early_end < 250:
            return None
        left = _ms(previous.end_sec) - max(_ms(previous.start_sec), early_start)
        right = early_end - start
        if left < 500 or right > 500 or left <= right:
            return None
    return onset


def repair_onsets(
    lines: list[LineSpan], speech_segments: list[VadSegment]
) -> tuple[list[LineSpan], list[OnsetCorrection]]:
    """Check stabilized lines on the full source timeline, across chunk boundaries."""
    speech = sorted((_ms(s.start_sec), _ms(s.end_sec)) for s in speech_segments)
    output = lines.copy()
    corrections = []
    cursor = 0
    for i, line in enumerate(lines):
        start, end = _ms(line.start_sec), _ms(line.end_sec)
        while cursor < len(speech) and speech[cursor][1] <= start:
            cursor += 1
        limit = cursor
        while limit < len(speech) and speech[limit][0] < end:
            limit += 1
        onset = _confirmed_onset(line, lines[i - 1] if i else None, speech[cursor:limit])
        if onset is not None:
            output[i] = replace(line, start_sec=onset / 1000)
            corrections.append(
                OnsetCorrection(i + 1, line.start_sec, onset / 1000, line.token_spans[0].end_sec)
            )
    return output, corrections
