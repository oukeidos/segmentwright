from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from .config import EDITOR_MODES, AppConfig, alignment_backend, resolve_alignment_model
from .env import load_gemini_api_key
from .media import require_ffmpeg
from .model_download import ensure_firered_vad_model


@dataclass(frozen=True)
class PreflightReport:
    ffmpeg_ok: bool
    gemini_key_ok: bool
    firered_model_dir_ok: bool
    python_modules_ok: bool
    cuda_ok: bool


VAD_MODULES = (
    "fireredvad",
    "huggingface_hub",
    "torch",
)
REQUIRED_RUNTIME_MODULES = (
    *VAD_MODULES,
    "torchaudio",
    "torchcodec",
    "nemo.collections.asr",
)


def run_preflight_checks(config: AppConfig) -> PreflightReport:
    require_ffmpeg()
    gemini_key_ok = False
    if config.source == "gemini":
        # Load only to validate presence. The key value must never be logged or persisted.
        load_gemini_api_key(config.env_file)
        gemini_key_ok = True
    required = VAD_MODULES if config.transcribe_only else REQUIRED_RUNTIME_MODULES
    if config.source == "gemini":
        required = (*required, "google.genai")
    elif config.scribe:
        if not config.scribe.local:
            required = (*required, "httpx")
        elif config.source != "kanaria" and (config.device == "cpu" or not cuda_available()):
            raise RuntimeError(f"--asr {config.source} requires CUDA")
    missing_modules = [name for name in required if not module_available(name)]
    if missing_modules:
        missing = ", ".join(missing_modules)
        context = (
            "paid Gemini transcription" if config.source == "gemini" else "Segmentwright processing"
        )
        raise RuntimeError(
            f"Missing ML runtime dependencies before {context}: "
            f"{missing}. Install product dependencies with `uv sync`."
        )
    if config.device == "cuda" and not cuda_available():
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    if config.segmentation in EDITOR_MODES and not config.transcribe_only and not cuda_available():
        raise RuntimeError(
            f"--segmentation {config.segmentation} requires CUDA. "
            "Use --segmentation keep-lines or llm for CPU alignment."
        )
    if not (config.scribe and config.transcribe_only):
        ensure_firered_vad_model(config)
    if (
        config.scribe
        and not config.scribe.local
        and not config.transcribe_only
        and config.segmentation not in EDITOR_MODES
        and alignment_backend(config) != "parakeet"
    ):
        # Catch a missing optional alignment runtime before incurring OpenRouter charges.
        from .aligners.timestamp import TimestampBackend

        TimestampBackend(
            config.device, resolve_alignment_model(config), config.language
        ).check_runtime()
    return PreflightReport(
        ffmpeg_ok=True,
        gemini_key_ok=gemini_key_ok,
        firered_model_dir_ok=True,
        python_modules_ok=True,
        cuda_ok=True,
    )


def module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())
