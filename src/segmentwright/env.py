from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values


def load_gemini_api_key(env_file: Path) -> str:
    env_file = env_file.expanduser()
    if not env_file.exists():
        raise FileNotFoundError(f"Gemini env file not found: {env_file}")
    values = dotenv_values(env_file)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = values.get(name)
        if value and value.strip():
            return value.strip()
    raise ValueError(
        f"Gemini API key not found in {env_file}; expected GEMINI_API_KEY or GOOGLE_API_KEY"
    )


def load_segmentation_default(env_file: Path, language: str) -> str | None:
    """Read only the effective language's setting, including for offline imports."""
    name = f"SEGMENTWRIGHT_{language.upper()}_SEGMENTATION"
    value = os.environ.get(name)
    if value is None and env_file.is_file():
        value = dotenv_values(env_file).get(name)
    return (value or "").strip() or None
