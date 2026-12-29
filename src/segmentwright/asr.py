"""Select the transcription source and validate its job paths."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .config import AppConfig
from .scribe import config as scribe
from .scribe.presets import PRESETS, asr_language_hint, asr_languages
from .vad import VadResult


class ListASR(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        descriptions = {
            "gemini": "Gemini (--gemini-model MODEL)",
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
        help="Required with --language for transcription. Omit when using --transcript.",
    )
    group.add_argument("--list-asr", action=ListASR, nargs=0, help="List ASR models and exit.")
    group.add_argument("--openrouter-model", help="Model ID for --asr openrouter.")
    group.add_argument("--openrouter-base-url", help="OpenRouter API base URL.")
    group.add_argument("--openrouter-api-key-env", help="Environment variable name for the key.")
    group.add_argument(
        "--timeout-sec", type=float, help="OpenRouter request or local worker timeout in seconds."
    )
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


def _validate_source(args: argparse.Namespace) -> None:
    if args.transcript is not None:
        if args.asr is not None:
            raise ValueError("--transcript cannot be combined with --asr")
        if args.transcribe_only:
            raise ValueError("--transcript cannot be used with --transcribe-only")
        return

    missing = []
    if args.asr is None:
        missing.append("--asr")
    if args.language is None:
        missing.append("--language")
    if missing:
        output = "output.json --transcribe-only" if args.transcribe_only else "output.srt"
        alternative = "" if args.transcribe_only else " Or use --transcript FILE instead."
        raise ValueError(
            f"Missing required transcription options: {', '.join(missing)}.{alternative}\n"
            f"Example: segmentwright input.wav {output} --asr cohere --language en"
        )


def parse_source(args: argparse.Namespace, *, artifacts_dir: Path) -> scribe.AppConfig | None:
    _validate_source(args)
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
    if args.transcript or args.asr == "gemini":
        if args.no_haas_speaker_split or any(
            x is not None
            for x in (
                args.haas_batch_size,
                args.cohere_batch_size,
                args.timeout_sec,
            )
        ):
            raise ValueError("Worker and timeout options require a local or OpenRouter ASR source")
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
        raise ValueError("Gemini options require --asr gemini")

    return scribe.parse_config(args, artifacts_dir=artifacts_dir)


def job_for(config: AppConfig) -> scribe.AppConfig:
    """Resolve paths only after the CLI has acquired its actual temporary work directory."""
    source = config.scribe
    if source is None:
        raise ValueError("Local or OpenRouter ASR source required")
    artifacts = config.artifacts_dir.resolve() / "asr"
    # Keep the final component intact so a late symlink cannot redirect publication.
    output = config.output_path.parent.resolve() / config.output_path.name
    if output.is_symlink():
        raise ValueError(f"Output must not be a symbolic link: {output}")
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
        overwrite=config.overwrite,
        output_path=output if config.transcribe_only else transcript,
    )
    scribe.validate_path_collisions(replace(job, output_path=output))
    scribe.validate_config(job)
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
