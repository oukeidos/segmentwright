"""Validate the final speech timeline and publish subtitle and speaker files together."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..file_output import publish
from ..subtitle_spec import Layout
from ..vad.base import VadSegment
from .reading import validate_adjustments


def flag_timing(rows: list[dict], speech: list[VadSegment]) -> int:
    """Mark displays with no overlapping speech. The reference clock is never an input."""
    intervals = sorted((round(s.start_sec * 1000), round(s.end_sec * 1000)) for s in speech)
    cursor = flagged = 0
    for row in rows:
        while cursor < len(intervals) and intervals[cursor][1] <= row["start_ms"]:
            cursor += 1
        if cursor == len(intervals) or intervals[cursor][0] >= row["end_ms"]:
            row["timing_warning"] = row.get("timing_warning") or "no_speech_overlap"
        if row.get("timing_warning"):
            flagged += 1
    return flagged


def display_rows(pred: dict, text: str, layout: Layout) -> list[tuple[str, int, int]]:
    """Check the complete mapping before writing subtitles or reporting speakers."""
    rate = layout.ms_per_char
    relaxation = pred.get("reading_time_relaxation")
    if relaxation is not None:
        if layout.strict_cps:
            raise ValueError("Strict CPS cannot be relaxed")
        applied = relaxation.get("applied_ms_per_character")
        if (
            relaxation.get("standard_ms_per_character") != rate
            or type(applied) is not int
            or not 0 < applied < rate
        ):
            raise ValueError("Invalid speech reading time relaxation")
        rate = applied
    rows = []
    pos = previous_end = 0
    cuts, breaks = [], []
    losses = [0] * len(pred["clock"])
    if "reading_shortfalls_ms" in pred:
        losses = pred["reading_shortfalls_ms"]
        validate_adjustments(pred["clock"], losses, rate, layout)
    for cue, clock, loss in zip(pred["cues"], pred["clock"], losses, strict=True):
        i, j, p, a, b = clock
        lines = cue["lines"]
        expected = [text[i:p], text[p:j]] if p else [text[i:j]]
        if (
            [cue[k] for k in ("i", "j", "p", "start_ms", "end_ms")] != clock
            or ("display_marker" in cue and type(cue["display_marker"]) is not bool)
            or (cue.get("display_marker") and not p)
            or i != pos
            or not (i < j <= len(text))
            or (p and not i < p < j)
            or lines != expected
            or any(not (1 <= len(x) <= layout.standard) for x in lines)
            or a < previous_end
            or b > pred["limit"]
            or b - a < max(layout.min_ms, (j - i) * rate - loss)
            or b - a > layout.max_ms
            or len(lines) > layout.max_lines
        ):
            raise ValueError(f"Invalid speech-syntax cue at character {pos}")
        if p:
            breaks.append(p)
        cuts.append(j)
        rows.append(("\n".join(lines), a, b))
        pos, previous_end = j, b
    if pos != len(text) or cuts[:-1] != pred["cuts"] or breaks != pred["lines"]:
        raise ValueError("speech-syntax output does not cover the source transcript exactly")
    return rows


def export_subtitles(
    output: Path,
    text: str,
    *,
    overwrite: bool = False,
    speaker_report: tuple[Path, dict] | None = None,
) -> None:
    """Stage each file on its destination filesystem. Publish the SRT last."""
    with TemporaryDirectory(prefix=".segmentwright-", dir=output.parent) as folder:
        srt = Path(folder) / "srt"
        srt.write_text(text, encoding="utf-8")
        if speaker_report is None:
            publish(srt, output, overwrite=overwrite)
            return
        speaker, payload = speaker_report
        if speaker == output:
            raise ValueError("Expected distinct subtitle and diagnostic paths")
        with TemporaryDirectory(prefix=".segmentwright-", dir=speaker.parent) as report_dir:
            meta, saved = Path(report_dir) / "meta", Path(report_dir) / "previous"
            meta.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            previous = overwrite and (speaker.exists() or speaker.is_symlink())
            if previous:
                shutil.copy2(speaker, saved, follow_symlinks=False)
            staged_info = meta.stat()
            publish(meta, speaker, overwrite=overwrite)
            try:
                publish(srt, output, overwrite=overwrite)
            except BaseException:
                # Never roll back a report another job published in the meantime.
                try:
                    current = speaker.lstat()
                except FileNotFoundError:
                    current = None
                if current is not None and os.path.samestat(staged_info, current):
                    if previous:
                        saved.replace(speaker)
                    else:
                        speaker.unlink(missing_ok=True)
                raise
