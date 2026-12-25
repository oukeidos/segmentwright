"""Interface contracts independent of installed models and network access."""

import json
from dataclasses import replace

import pytest

from segmentwright.cli import build_config, build_parser
from segmentwright.config import (
    COHERE_MODEL,
    DEFAULT_ENGLISH_ALIGNMENT_MODEL,
    resolve_alignment_model,
    resolve_segmentation,
)
from segmentwright.languages import CODES, LANGUAGES
from segmentwright.pipeline import run_pipeline
from segmentwright.prompts import get_prompt
from segmentwright.scribe.presets import PRESETS, asr_languages
from segmentwright.speech_syntax import LAYOUTS, text_models
from segmentwright.transcript import (
    NO_SPEECH_BY_LANGUAGE,
    TranscriptParseError,
    parse_plain_text_transcript,
)

pytestmark = pytest.mark.usefixtures("isolated_settings")


def config(*flags):
    return build_config(build_parser().parse_args(["input.wav", "trial.srt", *flags]))


def test_language_codes_and_names():
    assert set(CODES) == set("ko ja zh en de fr es it pt nl".split())
    assert len(set(NO_SPEECH_BY_LANGUAGE.values())) == len(CODES)
    assert LANGUAGES["zh"].name == "Mandarin Chinese"


@pytest.mark.parametrize("code", CODES)
def test_profiles_and_gemini(code):
    source = config("--asr", "gemini", "--language", code)
    assert source.language == code
    assert resolve_alignment_model(source) == COHERE_MODEL
    profile = LANGUAGES[code]
    assert LAYOUTS[code] == (profile.width, profile.ms_per_character)
    assert text_models.PACKS[code] == profile.pack
    assert profile.pack.startswith(code + "_")
    sentinel = NO_SPEECH_BY_LANGUAGE[code]
    for preset in ("subtitle-lines", "plain-transcript"):
        assert profile.name in get_prompt(preset, language=code)
    assert sentinel in get_prompt(source.prompt_preset, language=code)
    assert parse_plain_text_transcript(sentinel).lines == []
    with pytest.raises(TranscriptParseError, match="mixed"):
        parse_plain_text_transcript("x\n" + sentinel)


@pytest.mark.parametrize("code", CODES)
def test_local_and_remote_options(code):
    for preset in PRESETS:
        device = "cpu" if preset == "kanaria" else "cuda"
        flags = ["--language", code, "--asr", preset, "--device", device]
        if code in asr_languages(preset):
            job = config(*flags)
            assert job.scribe.language == code == job.language
        else:
            with pytest.raises(ValueError, match="language"):
                config(*flags)


def test_job_language_cannot_diverge_from_asr():
    job = config("--language", "es", "--asr", "cohere")
    with pytest.raises(ValueError, match="must match"):
        resolve_segmentation(replace(job, language="pt"))


@pytest.mark.parametrize("code", sorted(set(CODES) - {"ja", "en"}))
def test_legacy_backend_rejected_before_alignment(code):
    for mode in ("keep-lines", "llm"):
        flags = ["--asr", "gemini", "--segmentation", mode, "--language", code, "--alignment-model"]
        for model in ("parakeet", "custom/ctc"):
            with pytest.raises(ValueError, match="Parakeet"):
                config(*flags, model)
        assert resolve_alignment_model(config(*flags, "cohere")) == COHERE_MODEL


@pytest.mark.parametrize("mode", ["keep-lines", "llm"])
def test_imported_language_controls_parakeet_checkpoint(mode):
    flags = [
        "--transcript",
        "input.json",
        "--segmentation",
        mode,
        "--alignment-model",
        DEFAULT_ENGLISH_ALIGNMENT_MODEL,
    ]
    imported = config(*flags)
    resolved = resolve_segmentation(replace(imported, language="en"))
    assert resolve_alignment_model(resolved) == DEFAULT_ENGLISH_ALIGNMENT_MODEL
    for language in ("ja", "ko"):
        with pytest.raises(ValueError, match="Parakeet"):
            resolve_segmentation(replace(imported, language=language))
        with pytest.raises(ValueError, match="Parakeet"):
            config(*flags, "--language", language)


@pytest.mark.parametrize(
    ("contents", "message", "language"),
    [
        (
            '{"version":1,"language":"ko","chunks":[{"start":0,"end":1,"text":"별"}]}',
            "Parakeet",
            "ko",
        ),
        ('{"version":1,"chunks":[]}', "language is required", None),
        ('{"version":1,"language":"xx","chunks":[]}', "Unsupported transcript language", None),
        ("{", "not valid JSON", None),
    ],
)
def test_failed_import_keeps_original_error_in_summary(tmp_path, contents, message, language):
    transcript = tmp_path / "input.json"
    transcript.write_text(contents, encoding="utf-8")
    job = config(
        "--transcript",
        str(transcript),
        "--artifacts",
        str(tmp_path / "artifacts"),
        "--segmentation",
        "keep-lines",
        "--alignment-model",
        DEFAULT_ENGLISH_ALIGNMENT_MODEL,
    )
    with pytest.raises(ValueError, match=message) as exc:
        run_pipeline(replace(job, output_path=tmp_path / "output.srt"))
    summary = json.loads((job.artifacts_dir / "run_summary.json").read_text())
    errors = json.loads((job.artifacts_dir / "errors.json").read_text())
    assert summary["status"] == "failed"
    assert summary["language"] == language
    assert summary["alignment_model"] is summary["alignment_backend"] is None
    assert summary["error"]["message"] == errors["error"]["message"] == str(exc.value)


def test_list_asr_matches_choices(capsys):
    with pytest.raises(SystemExit) as result:
        build_parser().parse_args(["--list-asr"])
    assert result.value.code == 0
    table = capsys.readouterr().out.splitlines()
    assert "default" not in next(line for line in table if line.startswith("gemini "))
    for preset in ["gemini", "openrouter", *PRESETS]:
        row = next(i for i, line in enumerate(table) if line.startswith(preset + " "))
        assert table[row + 1].split("(")[0].split() == list(asr_languages(preset))


@pytest.mark.parametrize("code", CODES)
def test_optional_editor_preserves_source(code):
    from segmentwright.resegmentation.local_llm import (
        OllamaSegmentationConfig,
        build_ollama_resegmentation_payload,
    )

    job = OllamaSegmentationConfig("model", "http://localhost", language=code)
    source = "L’été, ３ — 서울 3.5"
    prompt = build_ollama_resegmentation_payload(source, job)["prompt"]
    assert LANGUAGES[code].name in prompt
    assert source in prompt and "Do not translate" in prompt
