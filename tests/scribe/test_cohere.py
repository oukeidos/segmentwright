"""Cohere preset, isolated installation, selective recovery and cache contracts."""

import hashlib
import json
import shutil
import wave
from dataclasses import replace

import pytest

from segmentwright.cli import main
from segmentwright.scribe.cohere import pipeline, runtime
from segmentwright.scribe.cohere.contract import validate_bounds, validate_result
from segmentwright.scribe.cohere.recovery import Transcript, peak, repair, retry_warnings, units
from segmentwright.scribe.pipeline import transcribe
from segmentwright.vad import VadResult, VadSegment

from .jobs import transcription_job


def config(folder, *extra):
    audio = folder / "test.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(bytes(2 * 16000 * 61))
    job = transcription_job(
        audio,
        folder / "out.json",
        "cohere",
        "--overwrite",
        "--artifacts",
        str(folder / "artifacts"),
        *extra,
    )
    job.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return job


def test_defaults(tmp_path):
    assert config(tmp_path, "--device", "cpu").cohere_batch_size == 1
    assert config(tmp_path, "--device", "cpu", "--cohere-batch-size", "3").cohere_batch_size == 3
    c = config(tmp_path)
    assert (c.target_chunk_sec, c.max_chunk_sec, c.min_retry_split_sec) == (27.2, 32, 32 / 3)
    assert c.cohere_batch_size == 8 and c.model == runtime.MODEL_REPO
    c = config(tmp_path, "--max-chunk-sec", "30", "--cohere-batch-size", "1", "--language", "en")
    assert c.target_chunk_sec == 25.5 and c.cohere_batch_size == 1
    with pytest.raises(ValueError, match="requires --asr cohere"):
        transcription_job("in.wav", "out.json", "openrouter", "--cohere-batch-size", "2")


@pytest.mark.parametrize(
    "args",
    [
        ("--max-chunk-sec", "36"),
        ("--cohere-batch-size", "0"),
        ("--target-chunk-sec", "33"),
        ("--haas-batch-size", "1"),
    ],
)
def test_invalid(tmp_path, args):
    with pytest.raises(ValueError):
        config(tmp_path, *args)


def test_management(tmp_path, monkeypatch, capsys):
    home = tmp_path / "runtime"
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(home))
    assert main(["models", "asr", "doctor", "cohere"]) == 1
    assert runtime.INSTALL in capsys.readouterr().err and not home.exists()
    with pytest.raises(ValueError, match="overlap"):
        config(tmp_path, "--cache-dir", str(home / "cache"))
    monkeypatch.setattr(runtime, "install", lambda: {"status": "ready"})
    assert main(["models", "asr", "install", "cohere"]) == 0


def test_recovery():
    normal = Transcript("お父さん、お父さん", True)
    assert peak("はい。" * 9, "ja") == 9
    assert peak("ハイ、はい。" * 5, "ja") == 10
    assert peak("go " * 10, "en") == 10
    assert peak("go " * 9, "en") == 9
    assert repair([normal], "ja", None)["texts"] == [normal.text]
    bad = Transcript("はい" * 195, False)

    def retry(ids):
        assert ids == [1]
        return [normal]

    r = repair([Transcript("よし", True), bad], "ja", retry)
    assert not r["unresolved"] and r["texts"][1] == normal.text
    assert r["recovery"][0]["warnings"] == ["internal_repeat"]
    assert r["recovery"][0]["old"] == 195
    assert repair([Transcript("text", False)], "en", None)["unresolved"] == [1]


@pytest.mark.parametrize(
    "candidate,reason",
    [
        (Transcript("続き", False), "length"),
        (Transcript("", True), "empty"),
        (Transcript("続き", True, True), "timing"),
        (Transcript("はい" * 10, True), "loop"),
        (Transcript("お父さん" * 3, True), "internal_repeat"),
        (Transcript("朝ごはんできたよ", True), "left_overlap_4"),
    ],
)
def test_uses_returned_retry_with_warning(candidate, reason):
    orig = Transcript("そう" * 12, True)
    result = repair([Transcript("朝ごはん", True), orig], "ja", lambda ids: [candidate])
    assert result["texts"][1] == candidate.text and result["raw"][1] == orig.text
    assert result["unresolved"] == ([2] if reason in ("length", "loop") else [])
    assert result["recovery"][0]["reject"] == []
    assert reason in result["recovery"][0]["warnings"]


def test_boundary():
    rows = [Transcript("えっ", True), Transcript("あ" * 20, False)]
    assert retry_warnings(rows, 1, Transcript("えっ本当", True), "ja") == ["left_overlap_2"]
    en = [Transcript("go home", True), Transcript("no " * 20, False)]
    assert retry_warnings(en, 1, Transcript("go home now", True), "en") == ["left_overlap_2"]


def test_contract():
    validate_bounds([[0, 560000]], 560000)
    for bounds in ([[1, 10]], [[0, 10], [11, 12]], [[0, 560001]], [[0, True]]):
        with pytest.raises(ValueError):
            validate_bounds(bounds, bounds[-1][1])
    with pytest.raises(ValueError):
        validate_result({"texts": ["a"], "raw": [None]}, 1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pipeline_cache(tmp_path, monkeypatch, device):
    c = config(tmp_path, "--device", device, "--cache-dir", str(tmp_path / "cache"))
    monkeypatch.setattr(runtime, "select_installation", lambda device: (tmp_path, device))
    monkeypatch.setattr(pipeline, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)

    class VAD:
        def __init__(self, **kwargs):
            pass

        def detect(self, audio):
            return VadResult(61, [VadSegment(1, 28), VadSegment(30, 59)], {})

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "FireRedVadBackend", VAD)
    calls = []

    def invoke(directory, job, output, timeout):
        calls.append(job)
        validate_bounds(job["bounds"], 61 * 16000)
        texts = ["はい。次！"] * len(job["bounds"])
        return dict(raw=texts, texts=texts, unresolved=[], recovery=[], stats={})

    monkeypatch.setattr(runtime, "invoke", invoke)
    transcribe(c)
    transcribe(c)
    data = json.loads(c.output_path.read_text())
    assert data["metadata"]["cache_hit"] and len(calls) == 1
    assert "beta" not in data["metadata"]
    assert data["chunks"][0]["text"] == "はい。\n次！"
    assert data["chunks"][-1]["end"] == 61
    transcribe(replace(c, language="en"))
    transcribe(replace(c, cohere_batch_size=2))
    transcribe(replace(c, target_chunk_sec=25))
    transcribe(replace(c, cache_enabled=False))
    assert len(calls) == 5

    # Seed caches produced by the previous worker without running inference.
    for language in ("ja", "de", "en"):
        job = replace(c, language=language, cache_dir=tmp_path / f"legacy-{language}")
        profile = runtime.profile
        previous = profile(device=device, before_unicode=True)
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "profile", lambda previous=previous, **kwargs: previous)
            transcribe(job)
        # Pre-release builds included a label in the cache key and transcript.
        entry = next((job.cache_dir / "cohere_transcripts").glob("*.json"))
        cached = json.loads(entry.read_text())
        assert "beta" not in cached["key"]
        cached["key"]["beta"] = True
        digest = hashlib.sha256(json.dumps(cached["key"], sort_keys=True).encode()).hexdigest()
        entry.write_text(json.dumps(cached))
        entry.rename(entry.with_name(f"{digest}.json"))
        before = len(calls)
        transcribe(job)
        assert "beta" not in json.loads(job.output_path.read_text())["metadata"]
        assert len(calls) == before + (language == "en")
        assert json.loads(job.output_path.read_text())["metadata"]["cache_hit"] == (
            language != "en"
        )
        transcribe(job)
        assert json.loads(job.output_path.read_text())["metadata"]["cache_hit"]


def test_failed_install_preserves_activation(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    root = runtime.root()
    root.mkdir()
    active = root / "active.json"
    active.write_text('{"id":"old"}')
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "uv")
    monkeypatch.setattr(runtime, "execute", lambda *a, **kw: None)
    monkeypatch.delenv("SEGMENTWRIGHT_SCRIBE_COHERE_MODEL_DIR", raising=False)
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    bad = tmp_path / "bad"
    bad.write_text("corrupt")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: bad)
    with pytest.raises(RuntimeError, match="integrity"):
        runtime.install()
    assert json.loads(active.read_text()) == {"id": "old"}


def test_profile_and_path_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    runtime.root().mkdir()
    for name, signature in [("../outside", runtime.profile()), ("ok", "stale")]:
        (runtime.root() / "active.json").write_text(json.dumps(dict(id=name, profile=signature)))
        with pytest.raises(RuntimeError, match="outdated"):
            runtime.load_installation()


def test_previous_installation_uses_current_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    directory = runtime.root() / "installs" / "existing"
    python = directory / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(runtime, "verify", lambda path, build: None)
    (runtime.root() / "active.json").write_text(
        json.dumps(dict(id="existing", profile=runtime.profile(legacy_recovery=True)))
    )
    assert runtime.load_installation() == directory


def test_warning_does_not_populate_cache(tmp_path, monkeypatch, capsys):
    c = config(tmp_path)
    monkeypatch.setattr(runtime, "select_installation", lambda device: (tmp_path, device))
    monkeypatch.setattr(pipeline, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)
    monkeypatch.setattr(pipeline.FireRedVadBackend, "detect", lambda self, a: VadResult(61, [], {}))

    def invoke(directory, job, output, timeout):
        rows = [Transcript("あ" * 12, False) for _ in job["bounds"]]
        return dict(**repair(rows, "ja", lambda ids: rows), stats={})

    monkeypatch.setattr(runtime, "invoke", invoke)
    transcribe(c)
    assert "accepted retry" in capsys.readouterr().err
    assert not list(c.cache_dir.rglob("*.json"))
    assert json.loads(c.output_path.read_text())["metadata"]["unresolved"]
    assert json.loads((c.artifacts_dir / "run_summary.json").read_text())["status"] == "warning"


@pytest.mark.parametrize("exception", [KeyboardInterrupt(), RuntimeError("GPU out of memory")])
def test_worker_failure_never_writes_output(tmp_path, monkeypatch, exception):
    c = config(tmp_path)
    monkeypatch.setattr(runtime, "select_installation", lambda device: (tmp_path, device))
    monkeypatch.setattr(pipeline, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)
    monkeypatch.setattr(pipeline.FireRedVadBackend, "detect", lambda self, a: VadResult(61, [], {}))

    def fail(*args):
        raise exception

    monkeypatch.setattr(runtime, "invoke", fail)
    with pytest.raises(type(exception)):
        transcribe(c)
    assert not c.output_path.exists() and not list(c.cache_dir.rglob("*.json"))


@pytest.mark.parametrize(
    "lang,token",
    [("ko", "맑음"), ("zh", "藍天"), ("de", "Straße"), ("fr", "L’été"), ("pt", "ação")],
)
def test_retry_unicode_uses_language_word_policy(lang, token):
    loop = (token + " ") * 10
    assert peak(loop, lang) == 10
    rows = [Transcript(token, True), Transcript(loop, True)]
    repaired = repair(rows, lang, lambda ids: [Transcript("OK", True)])
    assert repaired["texts"] == [token, "OK"]
    assert not repaired["unresolved"]


def test_english_recovery_uses_unicode_without_rewriting_the_transcript():
    text = "Café, résumé ＷＯＲＤ rock’n’roll"
    assert units(text, "en") == units(text, "fr") == ["café", "résumé", "word", "rock'n'roll"]
    distinct = Transcript("café cafè " * 5, True)
    repeated = Transcript("café cafe\u0301 " * 5, True)
    assert peak("café " * 9, "en") == 9
    assert peak(distinct.text, "en") < 10
    assert peak(repeated.text, "en") == 10

    def retry(ids):
        assert ids == [1]
        return [Transcript("fixed", True)]

    assert repair([distinct, repeated, Transcript(text, True)], "en", retry)["texts"] == [
        distinct.text,
        "fixed",
        text,
    ]


@pytest.mark.parametrize(
    ("build", "released"),
    [
        ("cpu", "7927de4d6575a06ea9ac75cafbf6668036c61a3f0768cca79c6c974d0cefea27"),
        ("cuda", "c1450a6323af166c0c9f8aea958f6519440dc57a292fc3070e065942788246ee"),
    ],
)
def test_before_unicode_uses_existing_models(tmp_path, monkeypatch, build, released):
    assert runtime.profile(device=build, before_unicode=True) == released
    assert runtime.profile(device=build) != released
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    directory = runtime.root() / "installs" / "old"
    python = directory / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    runtime._active(build).write_text(json.dumps(dict(id="old", profile=released)))
    verified = []
    monkeypatch.setattr(runtime, "verify", lambda path, build: verified.append((path, build)))
    assert runtime.select_installation(build) == (directory, build)
    assert verified == [(directory, build)]
