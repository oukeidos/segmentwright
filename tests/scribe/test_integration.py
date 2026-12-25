"""One-step Scribe jobs and imports of the same transcript should agree."""

import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from segmentwright import pipeline, preflight
from segmentwright.aligners.base import AlignmentResult, LineSpan
from segmentwright.cli import build_config, build_parser, main
from segmentwright.config import validate_config
from segmentwright.ollama import OllamaRuntimeStatus
from segmentwright.scribe import pipeline as scribe
from segmentwright.scribe.config import resolve_openrouter_api_key
from segmentwright.scribe.haas import runtime as haas
from segmentwright.scribe.local import runtime as granite
from segmentwright.scribe.presets import PRESETS
from segmentwright.scribe.result import ScribeResult
from segmentwright.vad import VadResult

from .test_pipeline import FakeTranscriber
from .test_segmentwright_contract import EXAMPLES, documents  # noqa: F401

pytestmark = pytest.mark.usefixtures("isolated_settings")


def config(tmp_path, *flags):
    media = tmp_path / "speech.wav"
    media.touch()
    if "--language" not in flags:
        flags = ("--language", "ja", *flags)
    output = "out.json" if "--transcribe-only" in flags else "out.srt"
    return build_config(build_parser().parse_args([str(media), str(tmp_path / output), *flags]))


def test_released_profiles():
    assert granite.profile(before_languages=True) == "bd939135d5f49b80ecbb"
    assert granite.profile(before_progress=True) == "e00b357b7a7faa342ff3"
    assert haas.profile(before_progress=True) == "cdb7e3659c134b212c47"
    assert granite.profile(scribe_071=True) == "fb4c39baaee7520e9094"
    assert haas.profile(legacy_install=False, before_progress=True) == "461b922fa95a64fd3b0a"
    assert haas.profile(legacy_install=True, before_progress=True) == "2da743e54c7d1c1ed042"


def test_explicit_gemini(tmp_path):
    cfg = config(tmp_path, "--asr", "gemini", "--gemini-model", "custom")
    assert cfg.source == "gemini" and cfg.scribe is None
    assert cfg.gemini_model == "custom" and cfg.segmentation == "speech-syntax"


def test_sources_and_defaults(tmp_path):
    assert config(tmp_path, "--asr", "openrouter").scribe.preset is None
    for name, preset in PRESETS.items():
        cfg = config(tmp_path, "--asr", name)
        assert cfg.scribe.model == preset.model
        assert cfg.source == name and cfg.segmentation == "speech-syntax"
        assert cfg.max_chunk_sec == {"cohere": 32, "kanaria": 32, "haas-ja": 29.5}.get(name, 180)
        if name not in {"kanaria", "haas-ja"}:
            assert (
                config(tmp_path, "--asr", name, "--language", "en").segmentation == "speech-syntax"
            )
    assert (
        config(tmp_path, "--asr", "openrouter", "--language", "en").segmentation == "speech-syntax"
    )
    assert (
        config(tmp_path, "--asr", "kanaria", "--segmentation", "keep-lines").segmentation
        == "keep-lines"
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--asr", "gemini", "--transcript", "input.json"],
        ["--asr", "cohere", "--gemini-model", "foo"],
        ["--asr", "granite", "--force-gemini"],
        ["--asr", "cohere", "--openrouter-api-key-env", "KEY"],
        ["--asr", "astra", "--openrouter-model", "custom"],
        ["--asr", "astra", "--haas-batch-size", "2"],
        ["--asr", "kanaria", "--language", "en"],
        ["--asr", "haas-ja", "--device", "cpu"],
        ["--asr", "cohere", "--transcribe-only", "--alignment-model", "cohere"],
        ["--asr", "openrouter", "--transcribe-only", "--segmentation", "llm"],
        ["--openrouter-model", "custom"],
    ],
)
def test_incompatible_flags(tmp_path, flags):
    with pytest.raises(ValueError):
        validate_config(config(tmp_path, *flags))


def test_openrouter_env_files(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def check(*more):
        return resolve_openrouter_api_key(config(tmp_path, "--asr", "openrouter", *more).scribe)

    for directory in [".segmentwright-scribe", ".segmentwright"]:
        parent = tmp_path / directory
        parent.mkdir()
        (parent / ".env").write_text("OPENROUTER_API_KEY=" + directory)
        assert check() == directory
    with pytest.raises(ValueError):
        check("--env-file", str(tmp_path / "empty"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "process")
    assert check() == "process"


def test_openrouter_transcribe_and_reuse_cache(tmp_path, monkeypatch):
    src = tmp_path / "sample.wav"
    src.touch()
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-value")
    monkeypatch.setattr(preflight, "load_gemini_api_key", unexpected)
    monkeypatch.setattr(
        preflight, "module_available", lambda name: name in (*preflight.VAD_MODULES, "httpx")
    )
    monkeypatch.setattr(preflight, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(scribe, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(scribe, "ensure_vad_directory", lambda path, **kwargs: path)
    monkeypatch.setattr(scribe, "normalize_to_wav", lambda src, dst: dst.touch())
    monkeypatch.setattr(scribe, "probe_duration", lambda *_: 2.0)
    monkeypatch.setattr(scribe, "split_wav", lambda *args: [src])
    monkeypatch.setattr(scribe.FireRedVadBackend, "detect", lambda *_: VadResult(2, [], {}))
    fake = FakeTranscriber()
    fake.close = lambda: None
    monkeypatch.setattr(scribe, "OpenRouterTranscriber", lambda **kwargs: fake)
    monkeypatch.setattr(pipeline, "segment_and_align", unexpected)
    for index in range(2):
        out = tmp_path / f"{index}.json"
        artifacts = tmp_path / f"artifacts{index}"
        assert (
            main(
                [
                    str(src),
                    str(out),
                    "--asr",
                    "openrouter",
                    "--language",
                    "en",
                    "--openrouter-model",
                    "test-id",
                    "--transcribe-only",
                    "--artifacts",
                    str(artifacts),
                    "--cache-dir",
                    str(tmp_path / "cache"),
                ]
            )
            == 0
        )
        data = json.loads(out.read_text())
        assert data["chunks"][0]["text"] == "hello" and data["metadata"]["model"] == "test-id"
        usage = json.loads((artifacts / "token_usage.json").read_text())
        assert usage["api_call_count"] == 1 - index and usage["cache_hit_count"] == index
        assert all("private-value" not in p.read_text() for p in artifacts.rglob("*.json"))
    assert len(fake.requests) == 1


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected transcription, provider lookup or retry")


def predictions(paths, requests, *args):
    results = {}
    for row in requests:
        text = row["text"]
        n = len(text)
        results[row["id"]] = dict(
            cuts=[],
            lines=[],
            clock=[[0, n, 0, 100, 1100]],
            limit=2000,
            cues=[
                dict(
                    i=0,
                    j=n,
                    p=0,
                    start_ms=100,
                    end_ms=1100,
                    lines=[text],
                    speaker_count=1,
                    best_guess=1,
                    two_speaker_score=0.0,
                    needs_review=False,
                )
            ],
        )
    return results


CASES = [
    (name, lang, engine)
    for name in EXAMPLES
    for lang in (["ja"] if name in {"haas-ja", "kanaria"} else ["ja", "en"])
    for engine in ["speech-syntax", "keep-lines", "llm", "ja-classic"]
    if engine != "ja-classic" or lang == "ja"
]


@pytest.mark.parametrize("name,lang,engine", CASES)
def test_one_step_matches_json_import(documents, monkeypatch, name, lang, engine):  # noqa: F811
    root = documents
    src = root / "sample.wav"
    src.touch()
    payload = json.loads((root / f"{name}-{lang}.json").read_text())
    payload["metadata"].update(source_id="sample", backend=name)
    # Model the local sources whose VAD always runs on CPU, even for GPU editing.
    gpu = engine == "speech-syntax"
    reuse = not gpu or name not in {"granite", "kanaria"}
    device = "cuda" if gpu and reuse else "cpu"
    vad = VadResult(5.0, [], dict(model_dir=str(root), device=device))

    def produce(job):
        if gpu:
            assert job.device == ("auto" if name == "kanaria" else "cuda")
        job.output_path.write_text(json.dumps(payload))
        return ScribeResult(payload, src, 5.0, vad)

    transcribe = Mock(side_effect=produce)
    monkeypatch.setattr(scribe, "transcribe", transcribe)
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda *_: None)
    monkeypatch.setattr(pipeline, "run_transcription_stage", unexpected)
    monkeypatch.setattr(pipeline, "plan_retries_for_generation", unexpected)
    monkeypatch.setattr(pipeline, "normalize_to_wav", unexpected)
    monkeypatch.setattr(pipeline, "probe_duration", lambda *_: 5.0)
    monkeypatch.setattr(pipeline, "extract_wav_segment", lambda *a, **kw: None)
    rerun = Mock(return_value=VadResult(5.0, [], dict(model_dir=str(root), device="cuda")))
    monkeypatch.setattr(pipeline, "run_vad_stage", rerun)
    from segmentwright.speech_syntax import runtime

    if engine == "speech-syntax":
        monkeypatch.setattr(pipeline.ja_runtime, "runtime_paths", unexpected)
        monkeypatch.setattr(pipeline.ja_runtime, "run_worker", unexpected)
        monkeypatch.setattr(runtime, "runtime_paths", lambda cfg, **kw: {"language": cfg.language})
        monkeypatch.setattr(runtime, "run_worker", predictions)
    else:
        monkeypatch.setattr(runtime, "runtime_paths", unexpected)
        monkeypatch.setattr(runtime, "run_worker", unexpected)
        monkeypatch.setattr(pipeline.ja_runtime, "runtime_paths", lambda *_: {"test": True})
        monkeypatch.setattr(pipeline.ja_runtime, "run_worker", predictions)
    monkeypatch.setattr(
        pipeline,
        "ManagedOllamaServer",
        lambda **kw: nullcontext(OllamaRuntimeStatus(True, "test", "test")),
    )
    monkeypatch.setattr(
        pipeline, "prepare_alignment_lines", lambda **kw: (kw["transcription"].transcript.lines, {})
    )
    monkeypatch.setattr(pipeline.TimestampBackend, "load", lambda self: None)

    def align(self, path, lines, offset):
        return AlignmentResult(
            [
                LineSpan(line, offset + i * 0.1, offset + i * 0.1 + 0.09, [])
                for i, line in enumerate(lines)
            ],
            {},
        )

    monkeypatch.setattr(pipeline.TimestampBackend, "align", align)
    args = ["--language", lang, "--firered-vad-model-dir", str(root)]
    if engine != "speech-syntax":
        args.extend(["--segmentation", engine])
    one = root / "one.srt"
    two = root / "two.srt"
    assert main([str(src), str(one), "--asr", name, "--artifacts", str(root / "run"), *args]) == 0
    assert rerun.call_count == int(not reuse)
    assert bool(vad.raw.get("reused_from_asr")) == reuse
    original = root / "run/asr/transcript_chunks.json"
    assert json.loads(original.read_text()) == payload
    monkeypatch.setattr(pipeline, "normalize_to_wav", lambda src, dst: dst.touch())
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: vad)
    imported = root / "imported"
    assert (
        main(
            [str(src), str(two), "--transcript", str(original), "--artifacts", str(imported), *args]
        )
        == 0
    )
    assert one.read_bytes() == two.read_bytes() and one.stat().st_size
    assert transcribe.call_count == 1
    assert not list(root.glob("*.speakers.json"))
    report = root / "run/speakers.json"
    imported_report = imported / "speakers.json"
    if engine in ("speech-syntax", "ja-classic"):
        assert report.read_bytes() == imported_report.read_bytes()
    else:
        assert not report.exists() and not imported_report.exists()


def test_preflight_blocks_paid_request_when_worker_missing(tmp_path, monkeypatch):
    src = tmp_path / "speech.wav"
    src.touch()
    monkeypatch.setattr(preflight, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(preflight, "module_available", lambda name: True)
    monkeypatch.setattr(preflight, "ensure_firered_vad_model", lambda config: None)
    check = Mock(side_effect=RuntimeError("missing runtime"))
    monkeypatch.setattr(pipeline.TimestampBackend, "check_runtime", check)
    monkeypatch.setattr(scribe, "transcribe", unexpected)
    assert (
        main(
            [
                str(src),
                str(tmp_path / "out.srt"),
                "--asr",
                "openrouter",
                "--language",
                "en",
                "--segmentation",
                "keep-lines",
            ]
        )
        == 1
    )
    check.assert_called_once()


def test_saved_transcript_survives_late_failure(tmp_path, monkeypatch):
    src = tmp_path / "input.wav"
    src.touch()
    run = tmp_path / "run"
    payload = dict(
        version=1,
        language="en",
        metadata=dict(source_id="sample", backend="cohere"),
        chunks=[dict(start=0, end=1, text="Yes")],
    )

    def produce(job):
        job.output_path.write_text(json.dumps(payload))
        return ScribeResult(payload, src, 1.0, None)

    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda *_: None)
    monkeypatch.setattr(scribe, "transcribe", produce)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: VadResult(1, [], {}))
    monkeypatch.setattr(pipeline, "extract_wav_segment", lambda *a, **kw: None)
    monkeypatch.setattr(
        pipeline, "segment_and_align", Mock(side_effect=ValueError("failed alignment"))
    )
    out = tmp_path / "out.srt"
    assert (
        main(
            [
                str(src),
                str(out),
                "--language",
                "en",
                "--asr",
                "cohere",
                "--segmentation",
                "keep-lines",
                "--artifacts",
                str(run),
            ]
        )
        == 1
    )
    assert json.loads((run / "asr/transcript_chunks.json").read_text()) == payload
    assert "failed alignment" in (run / "errors.json").read_text()
    assert not out.exists()


def test_work_paths_cannot_overwrite_jobs(tmp_path):
    run = tmp_path / "run"
    cfg = config(tmp_path, "--asr", "cohere", "--artifacts", str(run), "--overwrite")
    src = run / "asr/source.wav"
    src.parent.mkdir(parents=True)
    src.touch()
    args = [
        str(src),
        str(cfg.output_path),
        "--language",
        "ja",
        "--asr",
        "cohere",
        "--artifacts",
        str(run),
        "--overwrite",
    ]
    with pytest.raises(ValueError, match="generated audio"):
        validate_config(build_config(build_parser().parse_args(args)))


@pytest.mark.parametrize("mode", ["speech-syntax", "ja-classic"])
def test_editor_speaker_diagnostic_cannot_overwrite_scribe_cache(tmp_path, mode):
    cfg = config(
        tmp_path,
        "--asr",
        "cohere",
        "--segmentation",
        mode,
        "--artifacts",
        str(tmp_path / "run"),
        "--cache-dir",
        str(tmp_path / "run"),
        "--overwrite",
    )
    with pytest.raises(ValueError, match="Speaker output conflicts"):
        validate_config(cfg)
