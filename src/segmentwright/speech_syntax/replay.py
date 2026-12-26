"""Regenerate an SRT without opening the media or loading inference models."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import DEFAULT_ENV_FILE, AppConfig
from ..logging_utils import ConsoleReporter
from ..pipeline import export_editor, warn_reading_time
from ..resegmentation.ja_runtime import display_rows
from ..srt import SrtCue, build_final_assembly_report
from ..vad.base import VadSegment
from .analysis_store import restore
from .runner import render_saved
from .runtime import check_layout_runtime


def render_file(analysis: Path, output: Path, *, args: Namespace) -> None:
    check_layout_runtime()
    with TemporaryDirectory(prefix="speech-render-") as tmp:
        root = Path(tmp).resolve()
        artifacts = args.artifacts or root
        artifacts.mkdir(parents=True, exist_ok=True)
        reporter = ConsoleReporter(verbose=args.verbose, artifacts_dir=artifacts)
        reporter.run_start(
            input_path=analysis,
            output_path=output,
            mode="saved speech analysis",
            artifacts_dir=args.artifacts,
        )
        reporter.stage_start("Restore speech and syntax")
        header, rows, layout = restore(analysis, root, args)
        language = header["language"]
        if header["legacy_layout"]:
            reporter.detail("Using the original layout engine for this saved analysis.")
        duration = header["duration_sec"]
        reporter.stage_end("Restore speech and syntax", details=f"{language}, {len(rows)} chunks")
        config = AppConfig(
            input_path=analysis,
            output_path=output,
            language=language,
            env_file=DEFAULT_ENV_FILE,
            artifacts_explicit=args.artifacts is not None,
            artifacts_dir=artifacts,
            speaker_markers=args.speaker_markers,
            subtitle_style=args.subtitle_style,
            max_chars_per_line=args.max_chars_per_line,
            max_lines=args.max_lines,
            max_cps=args.max_cps,
            strict_cps=args.strict_cps,
            min_cue_duration=args.min_cue_duration,
            max_cue_duration=args.max_cue_duration,
        )
        name = "Subtitle layout and timing"
        reporter.stage_start(name, details=layout.widths()[0])
        predictions = render_saved(
            root,
            rows,
            language,
            layout,
            artifacts / "speech-syntax.log",
            lambda done: reporter.stage_progress(name, done, len(rows)),
        )
        cues, chunks = [], []
        for key, row in rows.items():
            pred = predictions[key]
            offset = row["offset_ms"]
            warn_reading_time(reporter, row["id"], pred)
            chunks.append((row["id"], offset, pred))
            for text, start, end in display_rows(
                pred, row["text"], mode="speech-syntax", language=language, spec=layout
            ):
                cues.append(SrtCue((offset + start) / 1000, (offset + end) / 1000, text))
        if not build_final_assembly_report(
            input_cues=cues, output_cues=cues, source_duration_sec=duration
        ).valid:
            raise ValueError("Invalid timing between rendered chunks")
        output.parent.mkdir(parents=True, exist_ok=True)
        export_editor(
            config,
            cues,
            chunks,
            [VadSegment(*span) for span in header["speech"]],
            duration,
            reporter,
            legacy_layout=header["legacy_layout"],
        )
        reporter.stage_end(name)
        reporter.run_success(output_path=output, artifacts_dir=args.artifacts, cue_count=len(cues))
