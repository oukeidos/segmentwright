from __future__ import annotations

import stat
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .engines import DEFAULT_SEGMENTATION, SEGMENTATION_MODES
from .languages import CODES
from .prompts import (
    PLAIN_TRANSCRIPT_PROMPT_PRESET,
    PROMPT_PRESETS,
)
from .resegmentation.local_llm import (
    DEFAULT_RESEGMENTATION_PROMPT_PRESET,
    RESEGMENTATION_PROMPT_PRESETS,
)

if TYPE_CHECKING:
    from .scribe.config import AppConfig as ScribeConfig

SUPPORTED_INPUT_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".mp3",
    ".m4a",
    ".wav",
}

DEFAULT_ENV_FILE = Path("~/.segmentwright/.env")
DEFAULT_FIRE_RED_VAD_MODEL_DIR = Path("~/.cache/segmentwright/FireRedVAD/VAD")
SUPPORTED_LANGUAGES = frozenset(CODES)
DEFAULT_GEMINI_MODEL = "gemini-4-helium"
DEFAULT_JAPANESE_ALIGNMENT_MODEL = "nvidia/parakeet-tdt_ctc-0.6b-ja"
DEFAULT_ENGLISH_ALIGNMENT_MODEL = "nvidia/parakeet-ctc-0.6b"
COHERE_MODEL = "CohereLabs/cohere-transcribe-2.0"
NEMOTRON_MODEL = "17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2"
LEGACY_ALIGNMENT_MODELS = {
    "ja": DEFAULT_JAPANESE_ALIGNMENT_MODEL,
    "en": DEFAULT_ENGLISH_ALIGNMENT_MODEL,
}
DEFAULT_ALIGNMENT_MODELS = LEGACY_ALIGNMENT_MODELS  # Backward-compatible Parakeet checkpoint map.
DEFAULT_TARGET_CHUNK_SEC = 180.0
DEFAULT_MAX_CHUNK_SEC = 180.0
DEFAULT_MIN_RETRY_SPLIT_SEC = 30.0
GEMINI_THINKING_LEVELS = {"minimal", "low", "medium", "high"}
RESPONSE_FORMATS = {"json_lines", "plain_text"}
DEFAULT_RESEGMENTATION_MODEL = "gemma4:12b"
DEFAULT_RESEGMENTATION_OLLAMA_URL = "http://localhost:11434"


@dataclass(frozen=True)
class AppConfig:
    input_path: Path
    output_path: Path
    artifacts_dir: Path
    env_file: Path
    artifacts_explicit: bool = False
    language: str | None = None  # Pending only while importing a transcript.
    language_explicit: bool = False
    gemini_model: str = DEFAULT_GEMINI_MODEL
    alignment_model: str | None = None
    repair: bool = True
    prompt_preset: str = PLAIN_TRANSCRIPT_PROMPT_PRESET
    prompt_text: str | None = None
    prompt_file: Path | None = None
    response_format: str = "plain_text"
    segmentation: str | None = DEFAULT_SEGMENTATION
    requested_segmentation: str | None = None
    explicit_ollama_options: bool = False
    speaker_markers: bool = True
    gemini_thinking_level: str | None = None
    gemini_temperature: float | None = None
    transcript_path: Path | None = None
    strict_transcript_chunks: bool = False
    transcript_chunk_warning_sec: float = DEFAULT_MAX_CHUNK_SEC
    resegmentation_model: str = DEFAULT_RESEGMENTATION_MODEL
    resegmentation_ollama_url: str = DEFAULT_RESEGMENTATION_OLLAMA_URL
    resegmentation_prompt: str = DEFAULT_RESEGMENTATION_PROMPT_PRESET
    resegmentation_max_retries: int = 3
    resegmentation_preserve_line_breaks: bool = True
    ollama_auto_pull: bool = False
    ollama_start_timeout_sec: float = 30.0
    firered_vad_model_dir: Path = DEFAULT_FIRE_RED_VAD_MODEL_DIR
    firered_vad_auto_download: bool = True
    device: str = "auto"
    speech_batch_size: int | None = None
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC
    min_retry_split_sec: float = DEFAULT_MIN_RETRY_SPLIT_SEC
    long_omission_sec: float = 60.0
    coverage_gap_merge_sec: float = 2.0
    max_retries: int = 1
    max_split_depth: int = 2
    max_retry_work_items: int | None = None
    cache_dir: Path | None = None
    cache_enabled: bool = True
    force_gemini: bool = False
    overwrite: bool = False
    verbose: bool = False
    transcribe_only: bool = False
    scribe: ScribeConfig | None = None
    max_chars_per_line: int | None = None
    max_lines: int | None = None
    max_cps: float | None = None
    min_cue_duration: float | None = None
    max_cue_duration: float | None = None
    strict_cps: bool = False
    save_analysis: Path | None = None
    subtitle_style: str | None = None

    @property
    def source(self) -> str:
        if self.transcript_path is not None:
            return "external_transcript"
        if self.scribe is not None:
            return self.scribe.preset or "openrouter"
        return "gemini"

    @property
    def resolved_cache_dir(self) -> Path:
        if self.cache_dir is not None:
            return self.cache_dir
        return self.artifacts_dir / "cache"

    @property
    def speaker_path(self) -> Path | None:
        if (
            self.artifacts_explicit
            and self.segmentation == "speech-syntax"
            and not self.transcribe_only
        ):
            return self.artifacts_dir / "speakers.json"
        return None


def _validate_destination(
    path: Path, label: str, *, overwrite: bool, protected: tuple[Path | None, ...]
) -> None:
    exists = path.exists()
    if path.is_symlink() or (exists and not path.is_file()):
        raise ValueError(f"{label} requires a regular file path without a symlink: {path}")
    if exists and not overwrite:
        raise ValueError(f"{label} already exists. Pass --overwrite to replace it: {path}")
    for parent in path.parents:
        if parent.is_dir():
            break
        if parent.exists() or parent.is_symlink():
            raise ValueError(f"{label} needs a directory at {parent}")

    dest = path.resolve()
    for other in protected:
        if other is None:
            continue
        source = other.resolve()
        if (
            dest.is_relative_to(source)
            or source.is_relative_to(dest)
            or (exists and source.exists() and dest.samefile(source))
        ):
            raise ValueError(f"{label} {path} conflicts with a job path: {other}")


_RENDER_ARTIFACTS = ("speech-syntax.json", "speakers.json", "speech-syntax.log")


def validate_render_paths(
    analysis: Path, output: Path, *, artifacts: Path | None, overwrite: bool
) -> None:
    if not analysis.is_file():
        raise ValueError(f"Expected a saved analysis file: {analysis}")
    if output.suffix.lower() != ".srt":
        raise ValueError(f"Output path must end with .srt: {output}")
    _validate_destination(output, "Output", overwrite=overwrite, protected=(analysis,))
    if artifacts is None:
        return
    if artifacts.exists() and not artifacts.is_dir():
        raise ValueError(f"Expected an artifacts directory: {artifacts}")
    if artifacts.is_dir() and not overwrite and any(artifacts.iterdir()):
        raise ValueError(
            f"Artifacts directory is not empty. Pass --overwrite to use it: {artifacts}"
        )
    protected = (analysis, output)
    for name in _RENDER_ARTIFACTS:
        path = artifacts / name
        _validate_destination(path, name, overwrite=overwrite, protected=protected)
        _check_artifact_links(path)
        protected += (path,)


# Leave room for an explicitly saved analysis alongside the run diagnostics.
_JOB_ARTIFACTS = (
    *_RENDER_ARTIFACTS,
    "alignment.json",
    "asr",
    "chunk_manifest.json",
    "chunk_qa.json",
    "chunks",
    "errors.json",
    "external_logs",
    "external_transcript",
    "final_assembly.json",
    "gemini_calls",
    "media.json",
    "model_lifecycle.json",
    "ollama",
    "ollama.json",
    "qa_report.json",
    "resegmentation",
    "retry_chunks",
    "retry_trace.json",
    "run_config.json",
    "run_summary.json",
    "source.wav",
    "token_usage.json",
    "transcripts.json",
    "vad.json",
)


def _job_inputs(config: AppConfig) -> tuple[Path | None, ...]:
    return (
        config.input_path,
        config.transcript_path,
        config.prompt_file,
        config.env_file,
        config.scribe.fallback_env_file if config.scribe else None,
    )


def _check_artifact_links(path: Path) -> None:
    """An old diagnostic file can alias an input outside the job directory."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f"Run artifacts must not be symbolic links: {path}")
    if stat.S_ISDIR(info.st_mode):
        for child in path.iterdir():
            _check_artifact_links(child)
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError(f"Expected an independent regular file for run artifact: {path}")


def validate_job_paths(config: AppConfig) -> None:
    """Reserve generated paths before normalization or even failure reporting can write."""
    inputs = _job_inputs(config)
    _validate_destination(
        config.output_path, "Output", overwrite=config.overwrite, protected=inputs
    )
    root = config.artifacts_dir.resolve()
    if root.exists() and not root.is_dir():
        raise ValueError(f"Expected an artifacts directory: {root}")
    output = config.output_path.resolve()
    protected = [p.resolve() for p in inputs if p is not None]
    if config.cache_enabled and config.transcript_path is None:
        cache = config.resolved_cache_dir.resolve()
        if cache.exists() and not cache.is_dir():
            raise ValueError(f"Expected a cache directory: {cache}")
        if config.source == "gemini":
            bucket = (cache / "gemini_transcripts").resolve()
            for path in (*protected, output):
                if path.is_relative_to(bucket) or bucket.is_relative_to(path):
                    raise ValueError(f"Job path {path} conflicts with the Gemini cache: {bucket}")
        if cache != root and cache.is_relative_to(root):
            protected.append(cache)
    for name in _JOB_ARTIFACTS:
        if name == "asr" and not config.scribe:
            # An import can resume from the previous job's ASR transcript.
            continue
        artifact = root / name
        for path in (*protected, output):
            if (
                name == "asr"
                and config.transcribe_only
                and path == output == artifact / "transcript_chunks.json"
            ):
                continue
            if path.is_relative_to(artifact) or artifact.is_relative_to(path):
                raise ValueError(f"Job path {path} conflicts with run artifact: {artifact}")
        if config.overwrite:
            _check_artifact_links(artifact)


def _validate_layout(config: AppConfig) -> None:
    if config.transcribe_only or config.segmentation not in (None, "speech-syntax"):
        for option in (
            "subtitle_style",
            "max_chars_per_line",
            "max_lines",
            "max_cps",
            "min_cue_duration",
            "max_cue_duration",
            "save_analysis",
        ):
            if getattr(config, option) is not None:
                raise ValueError(f"--{option.replace('_', '-')} requires the speech-syntax editor")
        if config.strict_cps:
            raise ValueError("--strict-cps requires the speech-syntax editor")
        return
    if config.language is not None:
        from .subtitle_spec import resolve_spec

        resolve_spec(config.language, config)
    if config.save_analysis is not None:
        _validate_destination(
            config.save_analysis,
            "--save-analysis",
            overwrite=config.overwrite,
            protected=(
                *_job_inputs(config),
                config.output_path,
                config.firered_vad_model_dir,
                config.resolved_cache_dir,
                *(config.artifacts_dir / name for name in _JOB_ARTIFACTS),
            ),
        )


def resolve_segmentation(config: AppConfig) -> AppConfig:
    """Validate the selected editor using the effective transcript language."""
    mode = config.segmentation if config.segmentation is not None else DEFAULT_SEGMENTATION
    _validate_layout(config)
    if config.speech_batch_size is not None:
        if config.transcribe_only or mode != "speech-syntax":
            raise ValueError("--speech-batch-size requires the speech-syntax editor")
        if config.speech_batch_size < 1:
            raise ValueError("--speech-batch-size must be positive")
    # A CPU request must reach the recognizer as well as the editor, even
    # when a library caller has replaced only the top-level device.
    if not config.transcribe_only and mode == "speech-syntax" and config.device == "auto":
        config = replace(config, device="cuda")
    scribe = config.scribe
    if scribe and config.device != "auto":
        # Kanaria always runs on CPU. Its parser rejects explicit CUDA.
        if scribe.preset != "kanaria" or config.device == "cpu":
            config = replace(config, scribe=replace(scribe, device=config.device))
    if scribe is not None:
        from .scribe.presets import asr_languages

        if config.language != scribe.language:
            raise ValueError("Transcript and ASR source languages must match")
        if config.language not in asr_languages(scribe.preset):
            raise ValueError(
                f"{config.source} does not support --language {config.language}. See --list-asr."
            )
    if config.transcribe_only:
        return replace(config, segmentation=None, requested_segmentation=None)
    if mode not in SEGMENTATION_MODES:
        raise ValueError(
            f"Invalid segmentation mode {mode!r}. Choose from {', '.join(SEGMENTATION_MODES)}."
        )
    if mode != "speech-syntax" and config.language is not None:
        resolve_alignment_model(config)
    config = replace(
        config,
        segmentation=mode,
        requested_segmentation=mode,
        repair=False if mode == "speech-syntax" else config.repair,
    )
    if mode == "speech-syntax":
        if config.alignment_model not in (None, "cohere", COHERE_MODEL):
            raise ValueError(
                f"--segmentation {mode} requires the built-in Cohere aligner. "
                "Use --segmentation llm or keep-lines for other aligners."
            )
        if config.explicit_ollama_options:
            raise ValueError("Ollama options require --segmentation llm")
        speaker = config.speaker_path
        if speaker is not None and (speaker.exists() or speaker.is_symlink()):
            protected = (config.input_path, config.transcript_path, config.output_path)
            if (
                not config.overwrite
                or speaker.is_symlink()
                or not speaker.is_file()
                or any(p and p.exists() and p.samefile(speaker) for p in protected)
            ):
                raise ValueError(
                    f"Speaker output already exists or conflicts with a job file: {speaker}"
                )
    return config


def default_artifacts_dir(input_path: Path, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    stem = input_path.stem or "input"
    return Path("artifacts") / f"{stem}-{stamp}"


def expand_path(path: Path) -> Path:
    return path.expanduser()


def default_alignment_model_for_language(language: str) -> str:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported alignment language: {language}")
    return COHERE_MODEL


def resolve_alignment_model(config: AppConfig) -> str:
    if config.alignment_model not in (None, "cohere", COHERE_MODEL, "nemotron", NEMOTRON_MODEL):
        if config.language not in LEGACY_ALIGNMENT_MODELS:
            raise ValueError(
                "Parakeet alignment supports ja and en only. Use --alignment-model cohere."
            )
        for language, model in LEGACY_ALIGNMENT_MODELS.items():
            if config.alignment_model == model and config.language != language:
                raise ValueError(f"That Parakeet checkpoint requires --language {language}")
    if config.alignment_model == "parakeet":
        return LEGACY_ALIGNMENT_MODELS[config.language]
    if config.alignment_model in (None, "cohere"):
        return default_alignment_model_for_language(config.language)
    if config.alignment_model == "nemotron":
        return NEMOTRON_MODEL
    return config.alignment_model


def alignment_backend(config: AppConfig) -> str:
    return {COHERE_MODEL: "cohere", NEMOTRON_MODEL: "nemotron"}.get(
        resolve_alignment_model(config), "parakeet"
    )


def validate_config(config: AppConfig) -> None:
    pending = config.transcript_path is not None and config.language is None
    if not pending and config.language not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(f"Invalid language {config.language!r}; expected one of: {supported}")

    _validate_layout(config)

    if config.alignment_model is not None and not config.alignment_model.strip():
        raise ValueError("--alignment-model must not be empty")

    if not config.input_path.exists():
        raise ValueError(f"Input file does not exist: {config.input_path}")

    suffix = config.input_path.suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_INPUT_EXTENSIONS))
        raise ValueError(f"Unsupported input extension {suffix!r}; supported: {supported}")

    if config.transcribe_only and config.transcript_path is not None:
        raise ValueError("--transcript cannot be used with --transcribe-only")
    if config.transcribe_only and config.alignment_model is not None:
        raise ValueError("--alignment-model cannot be used with --transcribe-only")
    output_suffix = ".json" if config.transcribe_only else ".srt"
    if config.output_path.suffix.lower() != output_suffix:
        raise ValueError(f"Output path must end with {output_suffix}: {config.output_path}")
    if config.output_path.is_dir():
        raise ValueError(f"Output path is a directory: {config.output_path}")
    if config.output_path.exists() and config.input_path.samefile(config.output_path):
        raise ValueError(f"Output path must not point to the input file: {config.output_path}")

    if config.device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Invalid device {config.device!r}; expected auto, cuda, or cpu")
    if (
        config.gemini_thinking_level is not None
        and config.gemini_thinking_level not in GEMINI_THINKING_LEVELS
    ):
        supported = ", ".join(sorted(GEMINI_THINKING_LEVELS))
        raise ValueError(
            f"Invalid Gemini thinking level {config.gemini_thinking_level!r}; "
            f"expected one of: {supported}"
        )
    if config.gemini_temperature is not None and not (0.0 <= config.gemini_temperature <= 2.0):
        raise ValueError("--temperature must be between 0.0 and 2.0")
    if config.response_format not in RESPONSE_FORMATS:
        supported = ", ".join(sorted(RESPONSE_FORMATS))
        raise ValueError(
            f"Invalid response format {config.response_format!r}; expected one of: {supported}"
        )
    if config.prompt_preset not in PROMPT_PRESETS:
        supported = ", ".join(sorted(PROMPT_PRESETS))
        raise ValueError(
            f"Invalid prompt preset {config.prompt_preset!r}; expected one of: {supported}"
        )
    if config.segmentation is not None and config.segmentation not in SEGMENTATION_MODES:
        supported = ", ".join(sorted(SEGMENTATION_MODES))
        raise ValueError(
            f"Invalid segmentation mode {config.segmentation!r}; expected one of: {supported}"
        )
    if config.resegmentation_prompt not in RESEGMENTATION_PROMPT_PRESETS:
        supported = ", ".join(sorted(RESEGMENTATION_PROMPT_PRESETS))
        raise ValueError(
            f"Invalid resegmentation prompt {config.resegmentation_prompt!r}; "
            f"expected one of: {supported}"
        )
    if config.resegmentation_max_retries < 0:
        raise ValueError("--resegmentation-max-retries must be >= 0")
    if not isinstance(config.ollama_auto_pull, bool):
        raise ValueError("ollama_auto_pull must be a boolean")
    if config.ollama_start_timeout_sec <= 0:
        raise ValueError("--ollama-start-timeout-sec must be greater than 0")
    if config.prompt_text is not None and config.prompt_file is not None:
        raise ValueError("--prompt-file and --prompt-text are mutually exclusive")
    if config.prompt_file is not None and not config.prompt_file.exists():
        raise ValueError(f"Prompt file does not exist: {config.prompt_file}")
    if config.transcript_path is not None:
        if not config.transcript_path.exists():
            raise ValueError(f"Transcript file does not exist: {config.transcript_path}")
        if config.transcript_path.suffix.lower() != ".json":
            raise ValueError(f"Transcript file must be JSON for now: {config.transcript_path}")
        if config.gemini_thinking_level is not None:
            raise ValueError("--gemini-thinking-level cannot be used with --transcript")
        if config.gemini_temperature is not None:
            raise ValueError("--temperature cannot be used with --transcript")
        if config.prompt_text is not None or config.prompt_file is not None:
            raise ValueError("--prompt-file/--prompt-text cannot be used with --transcript")
        if config.force_gemini:
            raise ValueError("--force-gemini cannot be used with --transcript")
        if config.transcript_chunk_warning_sec <= 0:
            raise ValueError("--transcript-chunk-warning-sec must be greater than 0")
    if not isinstance(config.firered_vad_auto_download, bool):
        raise ValueError("firered_vad_auto_download must be a boolean")

    if config.scribe and config.transcript_chunk_warning_sec <= 0:
        raise ValueError("--transcript-chunk-warning-sec must be greater than 0")
    if config.target_chunk_sec <= 0:
        raise ValueError("--target-chunk-sec must be greater than 0")
    if config.max_chunk_sec <= 0:
        raise ValueError("--max-chunk-sec must be greater than 0")
    if config.min_retry_split_sec <= 0:
        raise ValueError("--min-retry-split-sec must be greater than 0")
    if config.target_chunk_sec > config.max_chunk_sec:
        raise ValueError("--target-chunk-sec must not exceed --max-chunk-sec")

    if config.long_omission_sec <= 0:
        raise ValueError("--long-omission-sec must be greater than 0")
    if config.coverage_gap_merge_sec < 0:
        raise ValueError("--coverage-gap-merge-sec must be >= 0")
    if config.max_retries < 0:
        raise ValueError("--max-retries must be >= 0")
    if config.max_split_depth < 0:
        raise ValueError("--max-split-depth must be >= 0")
    if config.max_retry_work_items is not None and config.max_retry_work_items <= 0:
        raise ValueError("--max-retry-work-items must be greater than 0")

    if config.scribe:
        from .asr import job_for

        job_for(config)
    validate_job_paths(config)
    if (
        config.artifacts_explicit
        and config.artifacts_dir.exists()
        and any(config.artifacts_dir.iterdir())
        and not config.overwrite
    ):
        raise ValueError(
            f"Artifacts directory is not empty; pass --overwrite to use it: {config.artifacts_dir}"
        )
