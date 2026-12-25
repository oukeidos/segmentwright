"""Provider configuration through the Segmentwright command."""

from dataclasses import replace

import pytest

from segmentwright.languages import CODES
from segmentwright.scribe.config import ConfigError, resolve_openrouter_api_key, validate_config
from segmentwright.scribe.presets import asr_languages

from .jobs import transcription_job


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(b"wav")
    return path


@pytest.fixture
def cloud(audio, tmp_path):
    return transcription_job(
        audio, tmp_path / "out.json", "openrouter", "--env-file", str(tmp_path / ".env")
    )


def test_openrouter_defaults(cloud):
    assert cloud.model == "microsoft/mai-transcribe-2.5"
    assert cloud.preset is None
    assert cloud.openrouter_api_key_env == "OPENROUTER_API_KEY"
    assert not cloud.artifacts_explicit
    assert not cloud.artifacts_dir.exists()
    assert cloud.cache_dir == cloud.artifacts_dir.parent / "cache"


@pytest.mark.parametrize(
    "field, message",
    [
        ("input_path", "same file"),
        ("cache_dir", "cache-dir"),
        ("artifacts_dir", "artifacts"),
    ],
)
def test_output_collisions(cloud, field, message):
    with pytest.raises(ConfigError, match=message):
        validate_config(replace(cloud, output_path=getattr(cloud, field)))


def test_existing_output_requires_overwrite(cloud):
    cloud.output_path.write_text("{}")
    with pytest.raises(ConfigError, match="already exists"):
        validate_config(cloud)
    validate_config(replace(cloud, overwrite=True))


def test_resolve_api_key_from_env_file(cloud, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cloud.env_file.write_text("OPENROUTER_API_KEY=test-key\n")
    assert resolve_openrouter_api_key(cloud) == "test-key"


def test_environment_wins_over_env_file(cloud, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "process-key")
    cloud.env_file.write_text("OPENROUTER_API_KEY=file-key\n")
    assert resolve_openrouter_api_key(cloud) == "process-key"


def test_missing_api_key_fails_clearly(cloud, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OpenRouter API key not found"):
        resolve_openrouter_api_key(cloud)


def test_openrouter_model_override(audio, tmp_path):
    model = "microsoft/mai-transcribe-1.5"
    job = transcription_job(audio, tmp_path / "out.json", "openrouter", "--openrouter-model", model)
    assert job.model == model
    with pytest.raises(ValueError, match="requires --asr openrouter"):
        transcription_job(
            audio, tmp_path / "out.json", "mai-transcribe-2.5", "--openrouter-model", model
        )


@pytest.mark.parametrize(
    "preset,model",
    [
        ("mai-transcribe-2.5", "microsoft/mai-transcribe-2.5"),
        ("scribe-v2", "elevenlabs/scribe-v2"),
        ("qwen-3.8-omni-flash", "qwen/qwen3.8-omni-flash"),
    ],
)
def test_preset_resolves_model(audio, tmp_path, preset, model):
    job = transcription_job(audio, tmp_path / "out.json", preset)
    assert job.model == model and job.preset == preset


@pytest.mark.parametrize(
    "preset,languages",
    [
        ("kanaria", {"ja"}),
        ("haas-ja", {"ja"}),
        ("granite", {"ja", "en", "de", "fr", "es", "it", "pt"}),
        ("cohere", {"ja", "en", "ko", "zh", "de", "fr", "es", "it", "pt", "nl"}),
    ],
)
def test_local_language_preflight(audio, tmp_path, preset, languages):
    assert set(asr_languages(preset)) == languages
    for code in CODES:
        if code in languages:
            assert (
                transcription_job(audio, tmp_path / "out.json", preset, language=code).language
                == code
            )
        else:
            with pytest.raises(ValueError, match=rf"{preset} .*--language"):
                transcription_job(audio, tmp_path / "out.json", preset, language=code)


def test_granite_cpu_rejected_at_preflight(audio, tmp_path):
    with pytest.raises(ConfigError, match="granite requires CUDA"):
        transcription_job(audio, tmp_path / "out.json", "granite", "--device", "cpu")
