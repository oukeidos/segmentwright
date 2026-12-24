"""Explicit model presets; API routes still come from server metadata."""

from copy import deepcopy
from dataclasses import dataclass

from ..languages import CODES


@dataclass(frozen=True)
class Preset:
    model: str
    description: str
    output_version: str
    request_options: dict
    output_mode: str = "segments"
    prompt_in_user_message: bool = False
    languages: tuple[str, ...] = CODES

    def options(self) -> dict:
        return deepcopy(self.request_options)


PRESETS = {
    "astra": Preset(
        model="openai/gpt-6.3-astra",
        description="Subtitle lines split at speaker and phrase boundaries",
        output_mode="json_string_lines",
        output_version="subtitle-string-lines-v1",
        request_options={"response_format": {"type": "json_object"}},
        prompt_in_user_message=True,
    ),
    "kanaria": Preset(
        model="Parakeet-Inc/kanaria",
        languages=("ja",),
        description="Offline Japanese transcription on CPU with Kanaria Q8 (beta)",
        output_version="kanaria-transcript-v1",
        request_options={},
        output_mode="local",
    ),
    "cohere": Preset(
        model="CohereLabs/cohere-transcribe-2.0",
        description="Offline Cohere Transcribe 2.0 (beta)",
        output_version="cohere-transcript-v1",
        request_options={},
        output_mode="local",
    ),
    "haas-ja": Preset(
        model="third-intelligence/Haas-ja-v1.0",
        languages=("ja",),
        description="Offline Japanese Haas transcription with Nemotron speaker-turn chunks (beta)",
        output_version="haas-ja-transcript-v1",
        request_options={},
        output_mode="local",
    ),
    "granite": Preset(
        model="local/granite",
        languages=("ja", "en", "de", "fr", "es", "it", "pt"),
        description="Offline Granite transcription with selective Granite gap repair (beta)",
        output_version="local-transcript-v1",
        request_options={},
        output_mode="local",
    ),
    "qwen-audio-3.1-asr-flash": Preset(
        model="qwen/qwen-audio-3.1-asr-flash",
        description="Plain ASR text with timed empty chunks for no-speech responses",
        output_mode="text",
        output_version="qwen-asr-text-v1",
        request_options={},
    ),
    "qwen-3.8-omni-flash": Preset(
        model="qwen/qwen3.8-omni-flash",
        description="Subtitle lines as JSON strings; preserve returned text and line breaks",
        output_mode="json_string_lines",
        output_version="subtitle-string-lines-v1",
        request_options={
            "response_format": {"type": "json_object"},
            "reasoning": {"enabled": False},
            "max_tokens": 8192,
            "provider": {"require_parameters": True},
        },
    ),
    "mai-transcribe-2.5": Preset(
        model="microsoft/mai-transcribe-2.5",
        description="Verbatim transcription with profanity preserved and speaker-based line breaks",
        output_version="server-segment-lines-v1",
        request_options={
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
            "provider": {
                "options": {
                    "azure": {
                        "diarization": {"enabled": True},
                        "profanityFilterMode": "None",
                        "enhancedMode": {"modelOptions": {"transcribeStyle": "verbatim"}},
                    }
                }
            },
        },
    ),
    "scribe-v2": Preset(
        model="elevenlabs/scribe-v2",
        description="Preserve transcript text; add newlines at speaker changes",
        output_mode="speaker_words",
        output_version="speaker-word-newlines-v1",
        request_options={
            "response_format": "verbose_json",
            "timestamp_granularities": ["word"],
            "provider": {
                "options": {
                    "elevenlabs": {
                        "diarize": True,
                        "tag_audio_events": False,
                        "no_verbatim": False,
                    }
                }
            },
        },
    ),
}


def asr_languages(preset: str | None) -> tuple[str, ...]:
    """Accepted source codes. Cloud model support depends on the provider."""
    if preset in (None, "openrouter", "gemini"):
        return CODES
    return PRESETS[preset].languages


def asr_language_hint(preset: str | None) -> str:
    """How the selected source language reaches the recognizer."""
    if preset in (None, "openrouter"):
        return "language code or prompt"
    if preset == "gemini" or PRESETS[preset].output_mode == "json_string_lines":
        return "language prompt"
    if preset == "granite":
        return "auto-detect"
    if asr_languages(preset) == ("ja",):
        return "Japanese only"
    return "language code"
