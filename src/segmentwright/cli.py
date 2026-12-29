from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import replace
from pathlib import Path

from . import __version__, asr
from .config import (
    DEFAULT_ENV_FILE,
    DEFAULT_FIRE_RED_VAD_MODEL_DIR,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_CHUNK_SEC,
    DEFAULT_MIN_RETRY_SPLIT_SEC,
    DEFAULT_RESEGMENTATION_MODEL,
    DEFAULT_RESEGMENTATION_OLLAMA_URL,
    DEFAULT_RESEGMENTATION_PROMPT_PRESET,
    DEFAULT_SEGMENTATION,
    DEFAULT_TARGET_CHUNK_SEC,
    GEMINI_THINKING_LEVELS,
    RESEGMENTATION_PROMPT_PRESETS,
    RESPONSE_FORMATS,
    SEGMENTATION_MODES,
    SUPPORTED_LANGUAGES,
    AppConfig,
    default_artifacts_dir,
    expand_path,
    resolve_segmentation,
    validate_config,
    validate_render_paths,
)
from .logging_utils import configure_logging
from .model_source import add_model_source, using_model_source
from .pipeline import run_pipeline
from .prompts import PLAIN_TRANSCRIPT_PROMPT_PRESET, PROMPT_PRESETS, SUBTITLE_LINES_PROMPT_PRESET
from .subtitle_spec import SUBTITLE_STYLES
from .workdir import cleanup_stale_temp_workdirs, exclusive_artifacts, temporary_artifacts_dir


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["gui"]:
        from .gui import launch

        return launch(argv[1:])
    if argv[:1] in (["setup"], ["doctor"]):
        from .setup import manage

        return manage(argv[0], argv[1:])
    if argv[:2] == ["models", "asr"]:
        from .scribe.local_management import integrated_main

        return integrated_main(argv[2:])
    if argv[:1] == ["models"]:
        from .models import cli

        return cli(argv[1:])
    render = argv[:1] == ["render"]
    args = build_render_parser().parse_args(argv[1:]) if render else build_parser().parse_args(argv)
    config: AppConfig | None = None
    try:
        if render:
            configure_logging(args.verbose)
            args.analysis = expand_path(args.analysis)
            args.output = expand_path(args.output)
            if args.artifacts is not None:
                args.artifacts = expand_path(args.artifacts)
            validate_render_paths(
                args.analysis, args.output, artifacts=args.artifacts, overwrite=args.overwrite
            )
            from .speech_syntax.replay import render_file

            with exclusive_artifacts(args.artifacts, overwrite=args.overwrite):
                render_file(args.analysis, args.output, args=args)
            return 0
        config = build_config(args)
        configure_logging(config.verbose)
        with using_model_source(args.model_source):
            return run_with_artifacts_policy(config)
    except Exception as exc:  # noqa: BLE001 - CLI must turn failures into messages.
        if args.verbose and (render or config is not None):
            traceback.print_exception(exc, file=sys.stderr)
            return 1
        print(f"segmentwright: {exc}", file=sys.stderr)
        return 1


def run_with_artifacts_policy(config: AppConfig) -> int:
    protected = (
        config.input_path,
        config.output_path,
        config.transcript_path,
        config.save_analysis,
        config.env_file,
        config.firered_vad_model_dir,
        config.cache_dir,
        config.artifacts_dir,
    )
    cleanup_stale_temp_workdirs(protected_paths=tuple(p for p in protected if p is not None))
    if config.artifacts_explicit:
        return run_validated_pipeline(config)
    with temporary_artifacts_dir(input_path=config.input_path) as artifacts_dir:
        runtime_config = replace(config, artifacts_dir=artifacts_dir)
        return run_validated_pipeline(runtime_config)


def run_validated_pipeline(config: AppConfig) -> int:
    validate_config(config)
    artifacts = config.artifacts_dir if config.artifacts_explicit else None
    with exclusive_artifacts(artifacts, overwrite=config.overwrite):
        try:
            run_pipeline(config)
        except Exception:
            if (config.artifacts_dir / "errors.json").exists():
                return 1
            raise
    return 0


def add_layout_arguments(parser: argparse.ArgumentParser) -> None:
    layout = parser.add_argument_group("Speech-syntax subtitle layout")
    layout.add_argument(
        "--subtitle-style",
        choices=SUBTITLE_STYLES,
        help=(
            "Use standard (default, up to two lines and 7 seconds) or compact "
            "(one line, 20 or 48 characters, up to 4 seconds). Individual flags override the style."
        ),
    )
    layout.add_argument(
        "--max-chars-per-line",
        type=int,
        metavar="N",
        help="Maximum displayed characters per line (1 to 255), including speaker markers.",
    )
    layout.add_argument(
        "--max-lines", type=int, metavar="N", help="Maximum lines per subtitle cue (1 or 2)."
    )
    layout.add_argument(
        "--max-cps",
        type=float,
        metavar="CPS",
        help="Target maximum reading speed in characters per second (0.1 to 1000).",
    )
    layout.add_argument(
        "--strict-cps",
        action="store_true",
        help="Fail if the reading speed limit cannot be met.",
    )
    layout.add_argument(
        "--min-cue-duration",
        type=float,
        metavar="SEC",
        help="Minimum cue duration in seconds (0.001 to 60, in millisecond steps).",
    )
    layout.add_argument(
        "--max-cue-duration",
        type=float,
        metavar="SEC",
        help="Maximum cue duration in seconds (0.001 to 60, in millisecond steps).",
    )


def build_render_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmentwright render",
        description=(
            "Generate one SRT from a saved speech-syntax analysis without the original media, "
            "API keys or model inference."
        ),
    )
    parser.add_argument(
        "analysis", type=Path, metavar="ANALYSIS", help="File from --save-analysis."
    )
    parser.add_argument("output", type=Path, metavar="OUTPUT.srt")
    add_layout_arguments(parser)
    parser.add_argument(
        "--speaker-markers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mark two-speaker SRT cues with '- '.",
    )
    parser.add_argument("--artifacts", type=Path, metavar="DIR", help="Keep diagnostics in DIR.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    parser.add_argument("--verbose", action="store_true", help="Show diagnostic details.")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmentwright",
        description=(
            "Generate aligned SRT subtitles or a reusable transcript. "
            "Use --asr and --language to transcribe audio, or --transcript FILE to reuse text."
        ),
        epilog=(
            "Run segmentwright gui for the desktop app, "
            "segmentwright render --help to reuse a saved analysis, or "
            "segmentwright setup --help to install components, segmentwright doctor --help "
            "to check them, or segmentwright models --help for local model management."
        ),
    )
    asr.add_arguments(parser)
    add_model_source(parser)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help=".srt or .json with --transcribe-only")
    parser.add_argument(
        "--transcribe-only",
        action="store_true",
        help="Write transcript JSON for --transcript and skip segmentation and alignment.",
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        metavar="DIR",
        help=(
            "Keep diagnostics in DIR, including speakers.json for speech-syntax. "
            "Subtitle jobs write only the SRT by default."
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help=f"API key file (default: {DEFAULT_ENV_FILE}).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--language",
        choices=sorted(SUPPORTED_LANGUAGES),
        default=None,
        help=(
            "Source speech language (zh = Mandarin Chinese). See --list-asr for preset support. "
            "Required unless --transcript supplies the language."
        ),
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help=f"Gemini transcription model. Default: {DEFAULT_GEMINI_MODEL}.",
    )
    parser.add_argument(
        "--alignment-model",
        help=(
            "Forced aligner. speech-syntax requires cohere (2B, default). "
            "With llm or keep-lines, also accepts nemotron, parakeet or a Parakeet "
            "checkpoint ID (Parakeet is ja/en only)."
        ),
    )
    parser.add_argument(
        "--repair",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply timing repairs with llm or keep-lines (default: on).",
    )
    parser.add_argument(
        "--gemini-thinking-level",
        "--thinking-level",
        choices=sorted(GEMINI_THINKING_LEVELS),
        help="Optional Gemini thinkingLevel override for Gemini 3 models.",
    )
    parser.add_argument(
        "--gemini-temperature",
        "--temperature",
        type=float,
        help="Optional Gemini sampling temperature override.",
    )
    parser.add_argument(
        "--prompt-preset",
        choices=sorted(PROMPT_PRESETS),
        help="Select a built-in transcription prompt and its matching response format.",
    )
    parser.add_argument("--prompt-file", type=Path, help="Read a custom prompt from a UTF-8 file.")
    parser.add_argument("--prompt-text", help="Use a custom prompt string.")
    parser.add_argument(
        "--response-format",
        choices=sorted(RESPONSE_FORMATS),
        help=(
            "Gemini uses plain_text with plain-transcript and json_lines with subtitle-lines. "
            "Specifying either option selects the matching default for the other."
        ),
    )
    parser.add_argument(
        "--segmentation",
        choices=SEGMENTATION_MODES,
        help=(
            "speech-syntax (default) edits all supported languages on CUDA or CPU. "
            "llm uses a local model via Ollama. keep-lines aligns the supplied lines."
        ),
    )
    parser.add_argument(
        "--speaker-markers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mark two-speaker SRT cues with '- ' in speech-syntax.",
    )
    add_layout_arguments(parser)
    parser.add_argument(
        "--save-analysis",
        type=Path,
        metavar="PATH",
        help="Save speech-syntax analysis (gzipped JSON with transcript) for segmentwright render.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        help=("Use a pre-generated chunk-level transcript JSON and skip built-in ASR."),
    )
    parser.add_argument(
        "--strict-transcript-chunks",
        action="store_true",
        help="Treat imported transcript chunk validation warnings as errors.",
    )
    parser.add_argument(
        "--transcript-chunk-warning-sec",
        type=float,
        default=DEFAULT_MAX_CHUNK_SEC,
        help="Warn when an imported transcript chunk exceeds this duration.",
    )
    parser.add_argument(
        "--resegmentation-model",
        "--ollama-model",
        default=None,
        help="Local Ollama model for --segmentation llm.",
    )
    parser.add_argument(
        "--resegmentation-ollama-url",
        default=None,
        help="Ollama base URL for --segmentation llm.",
    )
    parser.add_argument(
        "--resegmentation-prompt",
        choices=sorted(RESEGMENTATION_PROMPT_PRESETS),
        help=(
            f"Local LLM segmentation prompt style. Default: {DEFAULT_RESEGMENTATION_PROMPT_PRESET}."
        ),
    )
    parser.add_argument(
        "--no-resegmentation-preserve-line-breaks",
        dest="resegmentation_preserve_line_breaks",
        action="store_false",
        default=None,
        help=(
            "Allow local resegmentation to merge across existing line boundaries "
            "(preserved by default)."
        ),
    )
    parser.add_argument(
        "--resegmentation-max-retries",
        type=int,
        default=None,
        help="Maximum local resegmentation retries after a quality-gate failure.",
    )
    parser.add_argument(
        "--ollama-auto-pull",
        action="store_true",
        help="Pull the configured Ollama model automatically if it is missing.",
    )
    parser.add_argument(
        "--ollama-start-timeout-sec",
        type=float,
        default=None,
        help="Seconds to wait for an auto-started Ollama server.",
    )
    parser.add_argument(
        "--firered-vad-model-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--no-firered-vad-auto-download", action="store_true")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Local inference device. Speech-syntax and Cohere default to CUDA. "
        "Use cpu for CPU-only inference. Other ASR presets have separate requirements.",
    )
    parser.add_argument(
        "--speech-batch-size",
        type=int,
        metavar="N",
        help="Cap MOSS and Cohere re-listening batches in speech-syntax. "
        "Reduce this to save memory. Initial transcription uses --cohere-batch-size.",
    )

    parser.add_argument("--target-chunk-sec", type=float)
    parser.add_argument("--max-chunk-sec", type=float)
    parser.add_argument(
        "--min-retry-split-sec",
        type=float,
        default=None,
    )

    parser.add_argument("--long-omission-sec", type=float, default=60.0)
    parser.add_argument("--coverage-gap-merge-sec", type=float, default=2.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-split-depth", type=int, default=2)
    parser.add_argument(
        "--max-retry-work-items",
        type=int,
        default=None,
        help="Limit additional retry children only. Default: unlimited.",
    )

    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--force-gemini", action="store_true")

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def build_config(args: argparse.Namespace) -> AppConfig:
    if args.transcribe_only and args.segmentation is not None:
        raise ValueError("--segmentation cannot be used with --transcribe-only")
    input_path = expand_path(args.input)
    artifacts_dir = (
        expand_path(args.artifacts) if args.artifacts else default_artifacts_dir(input_path)
    )
    source = asr.parse_source(args, artifacts_dir=artifacts_dir)
    transcript_path = expand_path(args.transcript) if args.transcript else None
    config = AppConfig(
        input_path=input_path,
        output_path=expand_path(args.output),
        artifacts_dir=expand_path(artifacts_dir),
        env_file=expand_path(args.env_file or DEFAULT_ENV_FILE),
        scribe=source,
        artifacts_explicit=args.artifacts is not None,
        language=args.language,
        language_explicit=args.language is not None,
        gemini_model=args.gemini_model or DEFAULT_GEMINI_MODEL,
        alignment_model=args.alignment_model,
        repair=args.repair,
        gemini_thinking_level=args.gemini_thinking_level,
        gemini_temperature=args.gemini_temperature,
        prompt_file=expand_path(args.prompt_file) if args.prompt_file else None,
        prompt_text=args.prompt_text,
        segmentation=None if args.transcribe_only else args.segmentation or DEFAULT_SEGMENTATION,
        speaker_markers=args.speaker_markers,
        subtitle_style=args.subtitle_style,
        max_chars_per_line=args.max_chars_per_line,
        max_lines=args.max_lines,
        max_cps=args.max_cps,
        strict_cps=args.strict_cps,
        min_cue_duration=args.min_cue_duration,
        max_cue_duration=args.max_cue_duration,
        save_analysis=expand_path(args.save_analysis) if args.save_analysis else None,
        explicit_ollama_options=args.ollama_auto_pull
        or any(
            v is not None
            for v in (
                args.resegmentation_model,
                args.resegmentation_ollama_url,
                args.resegmentation_prompt,
                args.resegmentation_max_retries,
                args.resegmentation_preserve_line_breaks,
                args.ollama_start_timeout_sec,
            )
        ),
        transcribe_only=args.transcribe_only,
        transcript_path=transcript_path,
        strict_transcript_chunks=args.strict_transcript_chunks,
        transcript_chunk_warning_sec=args.transcript_chunk_warning_sec,
        resegmentation_model=args.resegmentation_model or DEFAULT_RESEGMENTATION_MODEL,
        resegmentation_ollama_url=args.resegmentation_ollama_url
        or DEFAULT_RESEGMENTATION_OLLAMA_URL,
        resegmentation_prompt=args.resegmentation_prompt or DEFAULT_RESEGMENTATION_PROMPT_PRESET,
        resegmentation_max_retries=3
        if args.resegmentation_max_retries is None
        else args.resegmentation_max_retries,
        resegmentation_preserve_line_breaks=args.resegmentation_preserve_line_breaks is not False,
        ollama_auto_pull=args.ollama_auto_pull,
        ollama_start_timeout_sec=30.0
        if args.ollama_start_timeout_sec is None
        else args.ollama_start_timeout_sec,
        firered_vad_model_dir=source.firered_vad_model_dir
        if source
        else expand_path(args.firered_vad_model_dir or DEFAULT_FIRE_RED_VAD_MODEL_DIR),
        firered_vad_auto_download=not args.no_firered_vad_auto_download,
        device=args.device,
        speech_batch_size=args.speech_batch_size,
        target_chunk_sec=source.target_chunk_sec
        if source
        else (
            args.target_chunk_sec if args.target_chunk_sec is not None else DEFAULT_TARGET_CHUNK_SEC
        ),
        max_chunk_sec=source.max_chunk_sec
        if source
        else (args.max_chunk_sec if args.max_chunk_sec is not None else DEFAULT_MAX_CHUNK_SEC),
        min_retry_split_sec=source.min_retry_split_sec
        if source
        else (
            args.min_retry_split_sec
            if args.min_retry_split_sec is not None
            else DEFAULT_MIN_RETRY_SPLIT_SEC
        ),
        long_omission_sec=args.long_omission_sec,
        coverage_gap_merge_sec=args.coverage_gap_merge_sec,
        max_retries=args.max_retries,
        max_split_depth=args.max_split_depth,
        max_retry_work_items=args.max_retry_work_items,
        cache_dir=expand_path(args.cache_dir) if args.cache_dir else None,
        cache_enabled=not args.no_cache,
        force_gemini=args.force_gemini,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )
    config = resolve_segmentation(config)
    plain = config.segmentation in ("speech-syntax", "llm")
    # Built-in instructions and parsing must agree even when only one option
    # was supplied. Custom instructions keep the caller's choice of parser.
    if args.prompt_file is None and args.prompt_text is None:
        if args.prompt_preset is not None:
            plain = args.prompt_preset == PLAIN_TRANSCRIPT_PROMPT_PRESET
            expected = "plain_text" if plain else "json_lines"
            if args.response_format is not None and args.response_format != expected:
                raise ValueError(
                    f"--prompt-preset {args.prompt_preset} requires --response-format {expected}"
                )
        elif args.response_format is not None:
            plain = args.response_format == "plain_text"
    return replace(
        config,
        prompt_preset=args.prompt_preset
        or (PLAIN_TRANSCRIPT_PROMPT_PRESET if plain else SUBTITLE_LINES_PROMPT_PRESET),
        response_format=args.response_format or ("plain_text" if plain else "json_lines"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
