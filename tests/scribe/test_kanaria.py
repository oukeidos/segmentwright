"""Kanaria CPU contract and product routing, without downloading models."""

import json
import shutil
import wave
from dataclasses import replace

import pytest

from segmentwright.scribe.cli import main
from segmentwright.scribe.config import ConfigError, build_config, build_parser
from segmentwright.scribe.kanaria import pipeline, runtime, worker
from segmentwright.scribe.pipeline import run_pipeline
from segmentwright.vad import VadResult


def config(tmp_path, *extra):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(bytes(16000 * 2 * 40))
    args = [
        str(wav),
        str(tmp_path / "out.json"),
        "--preset",
        "kanaria",
        "--artifacts",
        str(tmp_path / "artifacts"),
        "--overwrite",
        *extra,
    ]
    return build_config(build_parser().parse_args(args))


def test_cpu_defaults(tmp_path):
    c = config(tmp_path)
    assert c.language == "ja" and c.model == runtime.MODEL["repo"]
    assert (c.target_chunk_sec, c.max_chunk_sec, c.min_retry_split_sec) == (27.2, 32, 32 / 3)
    c = config(tmp_path, "--max-chunk-sec", "20", "--device", "cpu")
    assert c.target_chunk_sec == 17 and c.min_retry_split_sec == 20 / 3


@pytest.mark.parametrize(
    "args",
    [
        ("--language", "en"),
        ("--device", "cuda"),
        ("--target-chunk-sec", "33"),
        ("--max-chunk-sec", "61"),
        ("--min-retry-split-sec", "nan"),
        ("--cohere-batch-size", "4"),
        ("--haas-batch-size", "1"),
    ],
)
def test_invalid(tmp_path, args):
    with pytest.raises(ConfigError):
        config(tmp_path, *args)


def test_local_commands(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(home))
    assert main(["local", "doctor", "--preset", "kanaria"]) == 1
    assert runtime.INSTALL in capsys.readouterr().err and not home.exists()
    with pytest.raises(ConfigError, match="overlap"):
        config(tmp_path, "--cache-dir", str(home / "cache"))
    monkeypatch.setattr(runtime, "install", lambda: {"preset": "kanaria"})
    assert main(["local", "install", "--preset", "kanaria"]) == 0
    assert json.loads(capsys.readouterr().out)["preset"] == "kanaria"


def test_install_and_integrity(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    monkeypatch.delenv("SEGMENTWRIGHT_SCRIBE_KANARIA_MODEL_DIR", raising=False)
    active = runtime.root() / "active.json"
    active.parent.mkdir()
    active.write_text('{"id":"old"}')
    bad = tmp_path / "wrong"
    bad.write_text("corrupt")
    downloads = []

    def download(repo, name, **kwargs):
        downloads.append((repo, name, kwargs))
        return bad

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "uv")
    monkeypatch.setattr(runtime, "execute", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="integrity"):
        runtime.install()
    assert json.loads(active.read_text()) == {"id": "old"}
    assert downloads[0] == (
        "Parakeet-Inc/kanaria",
        "encoder.q8.onnx",
        dict(subfolder="onnx/v1_0", revision=runtime.MODEL["revision"]),
    )
    assert len(downloads) == 6
    for key, sig in [("../escape", runtime.profile()), ("ok", "stale")]:
        active.write_text(json.dumps(dict(id=key, profile=sig)))
        with pytest.raises(RuntimeError, match="outdated"):
            runtime.load_installation()


def test_sample_boundaries(tmp_path):
    worker.validate_bounds([[0, 960000]], 960000)
    for b in ([], [[1, 12]], [[0, True]], [[0, 9], [8, 12]], [[0, 11]], [[0, 12.0]]):
        with pytest.raises(ValueError):
            worker.validate_bounds(b, 12)
    with pytest.raises(ValueError):
        worker.validate_bounds([[0, 960001]], 960001)
    with wave.open(str(tmp_path / "a.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(bytes(range(12)))
    assert list(worker.read_chunks(tmp_path / "a.wav", [[0, 1], [1, 6]])) == [
        bytes(range(2)),
        bytes(range(2, 12)),
    ]


@pytest.fixture
def local(tmp_path, monkeypatch):
    c = config(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(runtime, "load_installation", lambda: tmp_path)
    monkeypatch.setattr(pipeline, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)

    def detect(self, audio):
        assert self.device == "cpu"
        return VadResult(40, [], {})

    monkeypatch.setattr(pipeline.FireRedVadBackend, "detect", detect)
    return c


def test_offline_cache_and_empty(local, monkeypatch):
    calls = []

    def invoke(directory, job, output, timeout):
        calls.append(job)
        assert job["language"] == "ja"
        worker.validate_bounds(job["bounds"], 640000)
        return dict(texts=["はい。次！"] + [""] * (len(job["bounds"]) - 1), stats={})

    monkeypatch.setattr(runtime, "invoke", invoke)
    run_pipeline(local)
    run_pipeline(local)
    doc = json.loads(local.output_path.read_text())
    assert len(calls) == 1 and doc["metadata"]["cache_hit"]
    assert doc["chunks"][0]["text"] == "はい。\n次！"
    assert doc["chunks"][-1]["text"] == "" and doc["chunks"][-1]["end"] == 40
    run_pipeline(replace(local, cache_enabled=False))
    run_pipeline(replace(local, target_chunk_sec=22))
    assert len(calls) == 3
    for p in local.cache_dir.rglob("*.json"):
        p.write_text('{"key":{}}')
    with pytest.raises(ValueError, match="cache key"):
        run_pipeline(local)


@pytest.mark.parametrize(
    "bad", [None, {}, dict(texts=[], stats={}), dict(texts=[None, None], stats={})]
)
def test_bad_worker_result(local, monkeypatch, bad):
    monkeypatch.setattr(runtime, "invoke", lambda *a: bad)
    with pytest.raises(ValueError, match="worker result"):
        run_pipeline(local)
    assert not local.output_path.exists()
    assert not list(local.cache_dir.rglob("*.json"))


@pytest.mark.parametrize("extra", [1, 160, 800])
def test_preserve_short_final_chunk(local, extra):
    from segmentwright.scribe.local_dp import plan_recording

    total = 32 * 16000 + extra
    _, forced, bounds = plan_recording(
        local, total, "source", VadResult(total / 16000, [], {}), worker.validate_bounds
    )
    assert forced == 1
    assert bounds == [[0, 512000], [512000, total]]
