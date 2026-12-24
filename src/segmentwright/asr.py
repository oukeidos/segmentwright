"""Map Segmentwright options to the same Scribe settings as the compatibility CLI."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .config import (
    DEFAULT_ENV_FILE,
    DEFAULT_FIRE_RED_VAD_MODEL_DIR,
    DEFAULT_LANGUAGE,
    AppConfig,
)
from .scribe import config as scribe
from .scribe.presets import PRESETS, asr_language_hint, asr_languages
from .vad import VadResult


class ListASR(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        descriptions = {
            "gemini": "Gemini (default, --gemini-model MODEL)",
            "openrouter": "OpenRouter (--openrouter-model ID, default MAI without preset)",
            **{name: preset.description for name, preset in PRESETS.items()},
        }
        for name, description in descriptions.items():
            codes = " ".join(asr_languages(name))
            print(f"{name:<26} {description}")
            print(f"{'':26} {codes} ({asr_language_hint(name)})")
        print("zh means Mandarin. Cloud support depends on the provider and model.")
        parser.exit()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Transcription source")
    group.add_argument(
        "--asr",
        choices=["gemini", "openrouter", *sorted(PRESETS)],
        help="Choose the transcription source. Defaults to Gemini.",
    )
    group.add_argument("--list-asr", action=ListASR, nargs=0, help="List ASR models and exit.")
    group.add_argument("--openrouter-model", help="Model ID for --asr openrouter.")
    group.add_argument("--openrouter-base-url", help="OpenRouter API base URL.")
    group.add_argument("--openrouter-api-key-env", help="Environment variable name for the key.")
    group.add_argument("--timeout-sec", type=float, help="Scribe request or worker timeout.")
    group.add_argument("--max-request-retries", type=int, help="OpenRouter request retries.")
    group.add_argument("--haas-batch-size", type=int, help="Haas batch size (4).")
    group.add_argument(
        "--no-haas-speaker-split",
        action="store_true",
        help="Use FireRedVAD alone for Haas chunk planning.",
    )
    group.add_argument(
        "--cohere-batch-size", type=int, help="Initial Cohere ASR batch size (CUDA 8, CPU 1)."
    )


def parse_source(args: argparse.Namespace) -> scribe.AppConfig | None:
    if args.transcript and args.asr:
        raise ValueError("--transcript cannot be combined with --asr")
    if args.openrouter_model is not None and args.asr != "openrouter":
        raise ValueError("--openrouter-model requires --asr openrouter")
    preset = PRESETS.get(args.asr)
    cloud = args.asr == "openrouter" or (preset and preset.output_mode != "local")
    if not cloud and any(
        x is not None
        for x in (
            args.openrouter_api_key_env,
            args.openrouter_base_url,
            args.max_request_retries,
        )
    ):
        raise ValueError("OpenRouter options require an OpenRouter ASR source")
    if args.asr in (None, "gemini"):
        if args.no_haas_speaker_split or any(
            x is not None
            for x in (
                args.haas_batch_size,
                args.cohere_batch_size,
                args.timeout_sec,
            )
        ):
            raise ValueError("Scribe options require a Scribe --asr selection")
        return None
    if args.force_gemini or any(
        x is not None
        for x in (
            args.gemini_model,
            args.gemini_temperature,
            args.gemini_thinking_level,
            args.prompt_preset,
            args.prompt_text,
            args.prompt_file,
            args.response_format,
        )
    ):
        raise ValueError("Gemini options require --asr gemini or the default Gemini source")

    # Both CLIs must select the same chunk limits, preset and cache profile.
    options = argparse.Namespace(**vars(args))
    options.preset = args.asr if preset else None
    options.model = args.openrouter_model
    options.language = args.language or DEFAULT_LANGUAGE
    options.env_file = args.env_file or DEFAULT_ENV_FILE
    options.firered_vad_model_dir = args.firered_vad_model_dir or DEFAULT_FIRE_RED_VAD_MODEL_DIR
    if not args.firered_vad_model_dir and not options.firered_vad_model_dir.expanduser().exists():
        if scribe.DEFAULT_FIRE_RED_VAD_MODEL_DIR.expanduser().is_dir():
            options.firered_vad_model_dir = scribe.DEFAULT_FIRE_RED_VAD_MODEL_DIR
    if args.openrouter_api_key_env is None:
        options.openrouter_api_key_env = scribe.DEFAULT_OPENROUTER_API_KEY_ENV
    if args.openrouter_base_url is None:
        options.openrouter_base_url = scribe.DEFAULT_OPENROUTER_BASE_URL
    if args.max_request_retries is None:
        options.max_request_retries = scribe.DEFAULT_REQUEST_RETRIES
    try:
        source = scribe.parse_config(options)
    except scribe.ConfigError as error:
        raise ValueError(str(error).replace("--preset", "--asr")) from error
    return replace(
        source,
        fallback_env_file=(scribe.DEFAULT_ENV_FILE.expanduser() if args.env_file is None else None),
    )


def job_for(config: AppConfig) -> scribe.AppConfig:
    """Resolve paths only after the CLI has acquired its actual temporary work directory."""
    source = config.scribe
    if source is None:
        raise ValueError("Scribe source required")
    artifacts = config.artifacts_dir.resolve() / "asr"
    output = config.output_path.resolve()
    transcript = artifacts / "transcript_chunks.json"
    if artifacts.is_symlink():
        raise ValueError("The ASR artifacts directory must not be a symbolic link")
    if config.speaker_path is not None:
        speakers = config.speaker_path.resolve()
        if speakers.is_relative_to(artifacts) or speakers.is_relative_to(
            config.resolved_cache_dir.resolve()
        ):
            raise ValueError("Speaker output conflicts with ASR artifacts or cache")
    if output.is_relative_to(artifacts) and not (config.transcribe_only and output == transcript):
        raise ValueError("Output conflicts with the ASR artifacts directory")
    job = replace(
        source,
        artifacts_dir=artifacts,
        cache_dir=config.resolved_cache_dir.resolve(),
        output_path=output if config.transcribe_only else transcript,
    )
    try:
        scribe.validate_path_collisions(replace(job, output_path=output))
        scribe.validate_config(job)
    except scribe.ConfigError as error:
        raise ValueError(str(error).replace("--preset", "--asr")) from error
    return job


def reusable_vad(result: VadResult | None, config: AppConfig) -> bool:
    """Both stages consume the same normalized WAV and FireRed defaults."""
    from .cache import hash_file
    from .model_download import FIRERED_VAD_REQUIRED_FILES

    if result is None or not result.raw.get("model_dir"):
        return False
    previous = Path(result.raw["model_dir"])
    current = config.firered_vad_model_dir
    if (result.raw["device"] == "cuda") != (config.device == "cuda"):
        return False
    return previous.resolve() == current.resolve() or all(
        hash_file(previous / name) == hash_file(current / name)
        for name in FIRERED_VAD_REQUIRED_FILES
    )
