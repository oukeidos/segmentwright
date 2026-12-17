from __future__ import annotations

from pathlib import Path

DEFAULT_MODEL = "microsoft/mai-transcribe-2.5"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_ENV_FILE = Path("~/.segmentwright-scribe/.env")
DEFAULT_FIRE_RED_VAD_MODEL_DIR = Path("~/.cache/segmentwright-scribe/FireRedVAD/VAD")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_REQUEST_RETRIES = 3
