from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from ..config import (
    DEFAULT_ENV_FILE,
    DEFAULT_FIRE_RED_VAD_MODEL_DIR,
    DEFAULT_MAX_CHUNK_SEC,
    DEFAULT_MIN_RETRY_SPLIT_SEC,
    DEFAULT_TARGET_CHUNK_SEC,
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_LANGUAGES,
)
from . import defaults
from .presets import PRESETS, asr_languages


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
    cohere_batch_size: int = 8
    fallback_env_file: Path | None = None

    @property
    def local(self) -> bool:
        return self.preset is not None and PRESETS[self.preset].output_mode == "local"


def parse_config(args: argparse.Namespace, *, artifacts_dir: Path) -> AppConfig:
    """Build provider settings from the unified transcription arguments."""
    preset = None if args.asr == "openrouter" else args.asr
    vad_dir = args.firered_vad_model_dir or DEFAULT_FIRE_RED_VAD_MODEL_DIR
    if args.firered_vad_model_dir is None and not vad_dir.expanduser().exists():
        if defaults.DEFAULT_FIRE_RED_VAD_MODEL_DIR.expanduser().is_dir():
            vad_dir = defaults.DEFAULT_FIRE_RED_VAD_MODEL_DIR
    if preset and preset not in PRESETS:
        raise ConfigError(f"Unknown preset: {preset}")
    if args.haas_batch_size is not None and preset != "haas-ja":
        raise ConfigError("--haas-batch-size requires --asr haas-ja")
    if args.no_haas_speaker_split and preset != "haas-ja":
        raise ConfigError("--no-haas-speaker-split requires --asr haas-ja")
    batch = args.cohere_batch_size
    if batch is not None and preset != "cohere":
        raise ConfigError("--cohere-batch-size requires --asr cohere")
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
    artifacts_dir = normalize_path(artifacts_dir)
    cache_dir = normalize_path(args.cache_dir) if args.cache_dir else artifacts_dir / "cache"
    return AppConfig(
        input_path=input_path,
        output_path=output_path,
        artifacts_dir=artifacts_dir,
        artifacts_explicit=args.artifacts is not None,
        env_file=normalize_path(args.env_file or DEFAULT_ENV_FILE),
        fallback_env_file=defaults.DEFAULT_ENV_FILE.expanduser() if args.env_file is None else None,
        language=args.language,
        model=PRESETS[preset].model
        if preset
        else (
            args.openrouter_model if args.openrouter_model is not None else defaults.DEFAULT_MODEL
        ),
        preset=preset,
        openrouter_base_url=(
            args.openrouter_base_url
            if args.openrouter_base_url is not None
            else defaults.DEFAULT_OPENROUTER_BASE_URL
        ).rstrip("/"),
        openrouter_api_key_env=args.openrouter_api_key_env
        if args.openrouter_api_key_env is not None
        else defaults.DEFAULT_OPENROUTER_API_KEY_ENV,
        firered_vad_model_dir=normalize_path(vad_dir),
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
        haas_speaker_split=not args.no_haas_speaker_split,
        haas_batch_size=(4 if args.haas_batch_size is None else args.haas_batch_size),
        timeout_sec=args.timeout_sec,
        max_request_retries=args.max_request_retries
        if args.max_request_retries is not None
        else defaults.DEFAULT_REQUEST_RETRIES,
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
        raise ConfigError(f"--asr {config.preset} {reason}. Try --asr cohere instead.")
    if config.preset in ("granite", "haas-ja") and config.device == "cpu":
        raise ConfigError(f"--asr {config.preset} requires CUDA; use --device auto or cuda")
    if config.preset == "kanaria" and config.device == "cuda":
        raise ConfigError("--asr kanaria requires --device auto or cpu")


def validate_config(config: AppConfig) -> None:
    validate_asr(config)
    if not config.model.strip():
        raise ConfigError("--openrouter-model must not be empty")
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
