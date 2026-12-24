from __future__ import annotations

import argparse
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values

from ..config import (
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_CHUNK_SEC,
    DEFAULT_MIN_RETRY_SPLIT_SEC,
    DEFAULT_TARGET_CHUNK_SEC,
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_LANGUAGES,
)
from . import __version__
from .defaults import (
    DEFAULT_ENV_FILE,
    DEFAULT_FIRE_RED_VAD_MODEL_DIR,
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_API_KEY_ENV,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_REQUEST_RETRIES,
)
from .presets import PRESETS, asr_language_hint, asr_languages


class ConfigError(ValueError):
    """Raised when CLI configuration is invalid."""


@dataclass(frozen=True)
class AppConfig:
    input_path: Path
    output_path: Path
    artifacts_dir: Path
    env_file: Path
    language: str
    model: str
    openrouter_base_url: str
    openrouter_api_key_env: str
    firered_vad_model_dir: Path
    firered_vad_auto_download: bool
    device: str
    target_chunk_sec: float
    max_chunk_sec: float
    min_retry_split_sec: float
    timeout_sec: float | None
    max_request_retries: int
    cache_dir: Path
    cache_enabled: bool
    overwrite: bool
    verbose: bool
    haas_speaker_split: bool = True
    haas_batch_size: int = 4
    preset: str | None = None
    artifacts_explicit: bool = True
    cache_explicit: bool = False
    cohere_batch_size: int = 8
    fallback_env_file: Path | None = None

    @property
    def local(self) -> bool:
        return self.preset is not None and PRESETS[self.preset].output_mode == "local"


class ListPresetsAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print("PRESET             MODEL                        DESCRIPTION")
        for name, preset in PRESETS.items():
            print(f"{name:<18} {preset.model:<28} {preset.description}")
            print(f"  {', '.join(asr_languages(name))} ({asr_language_hint(name)})")
        print("Cloud language support depends on the provider. New cloud languages are unverified.")
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmentwright-scribe",
        description=(
            "Generate Segmentwright-compatible transcript chunk JSON. Required inputs are the "
            "positional INPUT media file and OUTPUT .json path; every flag below is optional."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Credential default: the API key is read from the environment variable named by "
            "--openrouter-api-key-env. If it is not in the process environment, the same name is "
            "looked up in --env-file. Local presets need no API key. "
            "Granite setup: segmentwright-scribe local install --preset granite. "
            "Diagnostics: segmentwright-scribe local doctor --preset granite."
        ),
    )
    required = parser.add_argument_group("required positional arguments")
    optional = parser.add_argument_group("optional flags")
    optional.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed package version and exit.",
    )
    required.add_argument(
        "input",
        type=Path,
        metavar="INPUT",
        help="Required media file to transcribe.",
    )
    required.add_argument(
        "output",
        type=Path,
        metavar="OUTPUT",
        help="Required Segmentwright transcript JSON path to write; must end with .json.",
    )
    optional.add_argument(
        "--language",
        choices=sorted(SUPPORTED_LANGUAGES),
        default=DEFAULT_LANGUAGE,
        help="Source language. Granite auto-detects speech and uses this for word handling.",
    )
    selection = optional.add_mutually_exclusive_group()
    selection.add_argument("--preset", choices=sorted(PRESETS), help="Model optimization preset.")
    optional.add_argument(
        "--list-presets",
        action=ListPresetsAction,
        nargs=0,
        help="List presets and exit without input files or credentials.",
    )
    selection.add_argument(
        "--model",
        default=None,
        help=f"OpenRouter audio-input model id (default: {DEFAULT_MODEL}); auto-detected API.",
    )
    optional.add_argument(
        "--artifacts",
        type=Path,
        help=(
            "Preserve run artifacts at this path; omitted uses a temporary directory "
            "deleted after the run."
        ),
    )
    optional.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Dotenv file used after process environment lookup.",
    )
    optional.add_argument(
        "--openrouter-api-key-env",
        default=DEFAULT_OPENROUTER_API_KEY_ENV,
        help="Environment variable name that contains the OpenRouter API key.",
    )
    optional.add_argument(
        "--openrouter-base-url",
        default=DEFAULT_OPENROUTER_BASE_URL,
        help="OpenRouter API base URL.",
    )
    optional.add_argument(
        "--target-chunk-sec",
        type=float,
        default=None,
        help="Preferred chunk duration for the Segmentwright-equivalent planner.",
    )
    optional.add_argument(
        "--max-chunk-sec",
        type=float,
        default=None,
        help="Hard maximum chunk duration before forced splitting.",
    )
    optional.add_argument(
        "--min-retry-split-sec",
        type=float,
        default=None,
        help="Minimum duration considered when forcing fallback chunk splits.",
    )
    optional.add_argument(
        "--firered-vad-model-dir",
        type=Path,
        default=DEFAULT_FIRE_RED_VAD_MODEL_DIR,
        help="Directory containing FireRedVAD model files.",
    )
    optional.add_argument(
        "--no-firered-vad-auto-download",
        action="store_true",
        help="Fail if FireRedVAD files are missing instead of downloading them.",
    )
    optional.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for VAD and Cohere inference. Cohere defaults to CUDA.",
    )
    optional.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Per-request OpenRouter timeout in seconds; omitted uses httpx default behavior.",
    )
    optional.add_argument(
        "--max-request-retries",
        type=int,
        default=DEFAULT_REQUEST_RETRIES,
        help="Retry count for transient OpenRouter failures.",
    )
    optional.add_argument(
        "--cache-dir",
        type=Path,
        help="Preserve transcript cache at this path; omitted means <artifacts>/cache.",
    )
    optional.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable transcript cache reads and writes.",
    )
    optional.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing OUTPUT file.",
    )
    optional.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress details to stderr.",
    )
    optional.add_argument(
        "--haas-batch-size",
        type=int,
        default=None,
        help="Haas inference batch size (default: 4); only for --preset haas-ja.",
    )
    optional.add_argument(
        "--no-haas-speaker-split",
        action="store_true",
        help="Use FireRedVAD-only chunks for --preset haas-ja.",
    )
    optional.add_argument(
        "--cohere-batch-size",
        type=int,
        help="Cohere inference batch size (CUDA 8, CPU 1). Only for --preset cohere.",
    )
    return parser


def build_config(args: argparse.Namespace, *, now: datetime | None = None) -> AppConfig:
    config = parse_config(args, now=now)
    validate_config(config)
    return config


def parse_config(args: argparse.Namespace, *, now: datetime | None = None) -> AppConfig:
    preset = getattr(args, "preset", None)
    if preset and args.model is not None:
        raise ConfigError("--preset and --model cannot be used together")
    if preset and preset not in PRESETS:
        raise ConfigError(f"Unknown preset: {preset}")
    if getattr(args, "haas_batch_size", None) is not None and preset != "haas-ja":
        raise ConfigError("--haas-batch-size requires --preset haas-ja")
    if getattr(args, "no_haas_speaker_split", False) and preset != "haas-ja":
        raise ConfigError("--no-haas-speaker-split requires --preset haas-ja")
    batch = getattr(args, "cohere_batch_size", None)
    if batch is not None and preset != "cohere":
        raise ConfigError("--cohere-batch-size requires --preset cohere")
    maximum = DEFAULT_MAX_CHUNK_SEC
    target = DEFAULT_TARGET_CHUNK_SEC
    minimum = DEFAULT_MIN_RETRY_SPLIT_SEC
    if preset == "haas-ja":
        maximum, target, minimum = 29.5, 25.0, 1.0
    if preset in {"cohere", "kanaria"}:
        maximum = 32.0 if args.max_chunk_sec is None else args.max_chunk_sec
        target, minimum = maximum * 0.85, maximum / 3
    elif args.max_chunk_sec is not None:
        maximum = args.max_chunk_sec
    input_path = normalize_path(args.input)
    output_path = normalize_path(args.output)
    artifacts_dir = (
        normalize_path(args.artifacts)
        if args.artifacts
        else default_artifacts_dir(input_path, now=now)
    )
    cache_dir = normalize_path(args.cache_dir) if args.cache_dir else artifacts_dir / "cache"
    return AppConfig(
        input_path=input_path,
        output_path=output_path,
        artifacts_dir=artifacts_dir,
        artifacts_explicit=args.artifacts is not None,
        cache_explicit=args.cache_dir is not None,
        env_file=normalize_path(args.env_file),
        language=args.language,
        model=PRESETS[preset].model
        if preset
        else (args.model if args.model is not None else DEFAULT_MODEL),
        preset=preset,
        openrouter_base_url=args.openrouter_base_url.rstrip("/"),
        openrouter_api_key_env=args.openrouter_api_key_env,
        firered_vad_model_dir=normalize_path(args.firered_vad_model_dir),
        firered_vad_auto_download=not args.no_firered_vad_auto_download,
        device=args.device,
        cohere_batch_size=(1 if preset == "cohere" and args.device == "cpu" else 8)
        if batch is None
        else batch,
        target_chunk_sec=args.target_chunk_sec if args.target_chunk_sec is not None else target,
        max_chunk_sec=maximum,
        min_retry_split_sec=(
            args.min_retry_split_sec if args.min_retry_split_sec is not None else minimum
        ),
        haas_speaker_split=not getattr(args, "no_haas_speaker_split", False),
        haas_batch_size=(
            4 if getattr(args, "haas_batch_size", None) is None else args.haas_batch_size
        ),
        timeout_sec=args.timeout_sec,
        max_request_retries=args.max_request_retries,
        cache_dir=cache_dir,
        cache_enabled=not args.no_cache,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


def normalize_path(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_absolute():
        return Path(os.path.realpath(expanded))
    return Path(os.path.realpath(Path.cwd() / expanded))


def default_artifacts_dir(input_path: Path, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    stem = input_path.stem or "input"
    return normalize_path(
        Path(tempfile.gettempdir()) / f"segmentwright-scribe-{stem}-{stamp}-{uuid.uuid4().hex}"
    )


def validate_asr(config: AppConfig) -> None:
    if config.language not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ConfigError(f"Invalid language {config.language!r}; expected one of: {supported}")
    if config.preset is not None and config.preset not in PRESETS:
        raise ConfigError(f"Unknown preset: {config.preset}")
    supported = asr_languages(config.preset)
    if config.language not in supported:
        if len(supported) == 1:
            reason = f"requires --language {supported[0]}"
        else:
            reason = (
                f"does not support --language {config.language}. Supported: {', '.join(supported)}"
            )
        raise ConfigError(f"--preset {config.preset} {reason}. Try --preset cohere instead.")
    if config.preset in ("granite", "haas-ja") and config.device == "cpu":
        raise ConfigError(f"--preset {config.preset} requires CUDA; use --device auto or cuda")
    if config.preset == "kanaria" and config.device == "cuda":
        raise ConfigError("--preset kanaria requires --device auto or cpu")


def validate_config(config: AppConfig) -> None:
    validate_asr(config)
    if not config.model.strip():
        raise ConfigError("--model must not be empty")
    if not config.openrouter_api_key_env.strip():
        raise ConfigError("--openrouter-api-key-env must not be empty")
    if not config.input_path.exists():
        raise ConfigError(f"Input file does not exist: {config.input_path}")
    if not config.input_path.is_file():
        raise ConfigError(f"Input path must be a file: {config.input_path}")
    suffix = config.input_path.suffix.lower()
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_INPUT_EXTENSIONS))
        raise ConfigError(f"Unsupported input extension {suffix!r}; supported: {supported}")
    validate_path_collisions(config)
    if config.output_path.suffix.lower() != ".json":
        raise ConfigError(f"Output path must end with .json: {config.output_path}")
    if config.output_path.exists() and config.output_path.is_dir():
        raise ConfigError(f"Output path is a directory: {config.output_path}")
    if config.output_path.exists() and not config.overwrite:
        raise ConfigError(f"Output file already exists; pass --overwrite: {config.output_path}")
    if config.artifacts_dir.exists() and config.artifacts_dir.is_file():
        raise ConfigError(f"Artifacts path is an existing file: {config.artifacts_dir}")
    if config.preset == "kanaria":
        if config.max_chunk_sec < 0.09:
            raise ConfigError("Kanaria requires max-chunk-sec >= 0.09")
        if not 0 < config.target_chunk_sec <= config.max_chunk_sec <= 60:
            raise ConfigError("Kanaria requires 0 < target-chunk-sec <= max-chunk-sec <= 60")
        if not 0 < config.min_retry_split_sec <= config.max_chunk_sec:
            raise ConfigError("Invalid Kanaria minimum chunk length")
    if config.preset == "cohere":
        if not 0 < config.target_chunk_sec <= config.max_chunk_sec <= 35:
            raise ConfigError("Cohere requires 0 < target-chunk-sec <= max-chunk-sec <= 35")
        if config.cohere_batch_size < 1:
            raise ConfigError("--cohere-batch-size must be positive")
        if not 0 < config.min_retry_split_sec <= config.max_chunk_sec:
            raise ConfigError("Invalid Cohere minimum chunk length")
    if config.preset == "haas-ja":
        if not 0 < config.target_chunk_sec <= config.max_chunk_sec <= 29.5:
            raise ConfigError("Haas requires 0 < target-chunk-sec <= max-chunk-sec <= 29.5")
        if config.haas_batch_size < 1:
            raise ConfigError("--haas-batch-size must be positive")
    if config.target_chunk_sec <= 0:
        raise ConfigError("--target-chunk-sec must be greater than 0")
    if config.max_chunk_sec <= 0:
        raise ConfigError("--max-chunk-sec must be greater than 0")
    if config.min_retry_split_sec <= 0:
        raise ConfigError("--min-retry-split-sec must be greater than 0")
    if config.max_chunk_sec < config.min_retry_split_sec:
        raise ConfigError("--max-chunk-sec must be >= --min-retry-split-sec")
    if config.timeout_sec is not None and config.timeout_sec <= 0:
        raise ConfigError("--timeout-sec must be greater than 0")
    if config.max_request_retries < 0:
        raise ConfigError("--max-request-retries must be >= 0")


def validate_path_collisions(config: AppConfig) -> None:
    if config.local:
        from .local.runtime import home

        root = home()
        for path in (config.input_path, config.output_path, config.artifacts_dir, config.cache_dir):
            resolved = path.resolve()
            if resolved.is_relative_to(root) or root.is_relative_to(resolved):
                raise ConfigError("Job paths must not overlap the local runtime directory")

    input_path = config.input_path
    output_path = config.output_path
    artifacts_dir = config.artifacts_dir
    cache_dir = config.cache_dir

    if same_path(input_path, output_path):
        raise ConfigError("Input and output paths must not refer to the same file")
    if same_path(artifacts_dir, output_path):
        raise ConfigError("--artifacts must not be the same path as OUTPUT")
    if same_path(cache_dir, output_path):
        raise ConfigError("--cache-dir must not be the same path as OUTPUT")
    if path_is_relative_to(output_path, cache_dir) or path_is_relative_to(cache_dir, output_path):
        raise ConfigError("--cache-dir must not contain OUTPUT or be inside OUTPUT")

    # Never let ffmpeg or chunk cleanup replace an input stored inside a work directory.
    if same_path(input_path, artifacts_dir / "source.wav") or path_is_relative_to(
        input_path, artifacts_dir / "chunks"
    ):
        raise ConfigError("Input conflicts with generated audio files")
    if path_is_relative_to(output_path, artifacts_dir) and output_path.name in {
        "run_summary.json",
        "run_config.json",
        "errors.json",
        "vad.json",
        "model_route.json",
        "media.json",
        "chunk_manifest.json",
        "raw_transcript.json",
        "repair-audit.json",
        "recovery.json",
        "speaker-plan.json",
    }:
        raise ConfigError("Output conflicts with a run artifact")


def same_path(left: Path, right: Path) -> bool:
    if left.exists() and right.exists():
        try:
            return left.samefile(right)
        except OSError:
            pass
    return Path(os.path.realpath(left)) == Path(os.path.realpath(right))


def path_is_relative_to(path: Path, maybe_parent: Path) -> bool:
    try:
        path.relative_to(maybe_parent)
        return True
    except ValueError:
        return False


def resolve_openrouter_api_key(config: AppConfig) -> str:
    value = os.environ.get(config.openrouter_api_key_env)
    if value is None:
        value = load_env_file(config.env_file).get(config.openrouter_api_key_env)
    if value is None and config.fallback_env_file:
        value = load_env_file(config.fallback_env_file).get(config.openrouter_api_key_env)
    if value is None or not value.strip():
        raise ConfigError(
            f"OpenRouter API key not found; expected non-empty "
            f"{config.openrouter_api_key_env} in environment or {config.env_file}"
        )
    return value.strip()


def load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values = dotenv_values(path)
    return {key: value for key, value in values.items() if value is not None}
