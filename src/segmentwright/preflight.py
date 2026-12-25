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
    elif config.scribe and not config.scribe.local:
        required = (*required, "httpx")
    missing_modules = [name for name in required if not module_available(name)]
    if missing_modules:
        missing = ", ".join(missing_modules)
        context = (
            "paid Gemini transcription" if config.source == "gemini" else "Segmentwright processing"
        )
        raise RuntimeError(
            f"Missing ML runtime dependencies before {context}: "
            f"{missing}. Run ./install" + (" --device cpu" if config.device == "cpu" else "")
        )
    local_asr = config.source if config.scribe and config.scribe.local else None
    editor = config.segmentation if not config.transcribe_only else None
    if local_asr in ("haas-ja", "granite"):
        if config.device == "cpu" or not cuda_available():
            raise RuntimeError(f"--asr {local_asr} requires CUDA")
    elif local_asr == "cohere" and config.device != "cpu":
        if not cuda_available():
            raise RuntimeError("--asr cohere requires CUDA by default. Use --device cpu.")
    elif config.device == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA is not available. Use --device cpu for speech-syntax.")
    elif editor == "ja-classic" or (editor == "speech-syntax" and config.device == "auto"):
        if not cuda_available():
            raise RuntimeError(
                f"--segmentation {editor} requires CUDA by default. "
                "Use --segmentation speech-syntax --device cpu for CPU editing."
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
