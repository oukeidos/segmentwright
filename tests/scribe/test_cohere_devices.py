"""Device-specific Cohere environments and cache behavior without model downloads."""

import json
import runpy
import shutil
import sys
import wave
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from segmentwright.languages import CODES
from segmentwright.scribe.cohere import contract, pipeline, recovery, runtime
from segmentwright.scribe.config import build_config, build_parser
from segmentwright.vad import VadResult


def activate(name, marker, signature):
    directory = runtime.root() / "installs" / name
    python = directory / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    runtime.atomic_json(runtime.root() / marker, dict(id=name, profile=signature))
    return directory


def test_separate_activations_and_verified_cuda_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    verified = []
    monkeypatch.setattr(runtime, "verify", lambda path, build: verified.append(path))
    cuda = activate("old", "active.json", runtime.profile(legacy_worker=True))
    assert runtime.load_installation() == runtime.load_installation("cpu") == cuda
    cpu = activate("new", "active-cpu.json", runtime.profile(device="cpu"))
    assert runtime.load_installation("cpu") == cpu
    assert runtime.load_installation("auto") == cuda
    assert verified == [cuda, cuda, cpu, cuda]
    marker = runtime.root() / "active-cpu.json"
    runtime.atomic_json(marker, dict(id="new", profile=runtime.profile()))
    with pytest.raises(RuntimeError, match="outdated.*--device cpu"):
        runtime.load_installation("cpu")


def test_cpu_install_and_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "uv")
    commands = []
    monkeypatch.setattr(runtime, "execute", lambda command, **kw: commands.append(command))
    monkeypatch.setattr(runtime, "install_weights", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "VAD_HASHES", {})
    monkeypatch.setattr(runtime, "verify", lambda path, build: None)
    monkeypatch.setattr(runtime, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(runtime, "invoke", lambda directory, job, output, timeout: job)
    info = runtime.install("cpu")
    assert info["checks"] == {"probe": True, "device": "cpu"}
    sync = commands[1]
    assert sync[-4:] == [
        "--require-hashes",
        "--torch-backend",
        "cpu",
        str(runtime.PACKAGE / "cohere-cpu.lock"),
    ]
    lock = (runtime.PACKAGE / "cohere-cpu.lock").read_text()
    packages = [line for line in lock.splitlines() if line.startswith(("torch==", "torchaudio=="))]
    assert len(packages) == 2 and all("+cpu" in package for package in packages)
    assert not any(line.startswith(("nvidia-", "cuda-", "triton==")) for line in lock.splitlines())
    data = json.loads((runtime.root() / "active-cpu.json").read_text())
    python = runtime.root() / "installs" / data["id"] / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    assert runtime.doctor("cpu")["checks"] == info["checks"]
    with pytest.raises(RuntimeError, match="not installed"):
        runtime.load_installation()
    monkeypatch.setattr(runtime, "invoke", lambda *a: {"device": "cuda"})
    with pytest.raises(RuntimeError, match="CPU inference probe failed"):
        runtime.install("cpu")
    assert json.loads((runtime.root() / "active-cpu.json").read_text()) == data


def test_cpu_masks_cuda_before_worker_imports(tmp_path, monkeypatch):
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        (tmp_path / "cohere-result.json").write_text("{}")

    monkeypatch.setattr(runtime, "execute", execute)
    for device in ("cpu", "cuda"):
        runtime.invoke(tmp_path, dict(device=device), tmp_path, 1)
    assert commands[0][:2] == ["/usr/bin/env", "CUDA_VISIBLE_DEVICES="]
    assert commands[0][2:] == commands[1]


def test_device_separates_transcript_cache_and_drives_vad(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "env"))
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(bytes(32000))
    config = build_config(
        build_parser().parse_args(
            [
                str(audio),
                str(tmp_path / "out.json"),
                "--preset",
                "cohere",
                "--overwrite",
                "--artifacts",
                str(tmp_path / "artifacts"),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    )
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pipeline, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)
    monkeypatch.setattr(runtime, "select_installation", lambda device: (tmp_path, "cuda"))
    vad_devices, asr_devices = [], []

    def detect(self, audio):
        vad_devices.append(self.device)
        return VadResult(1, [], {})

    def invoke(directory, job, output, timeout):
        asr_devices.append(job["device"])
        return dict(raw=["test"], texts=["test"], unresolved=[], recovery=[], stats={})

    monkeypatch.setattr(pipeline.FireRedVadBackend, "detect", detect)
    monkeypatch.setattr(runtime, "invoke", invoke)
    results = [
        pipeline.run(replace(config, device=device)).payload["metadata"]
        for device in ("auto", "cuda", "cpu", "cpu")
    ]
    assert [m["cache_hit"] for m in results] == [False, True, False, True]
    assert [m["precision"] for m in results] == ["bfloat16"] * 2 + ["float32"] * 2
    assert vad_devices == [m["device"] for m in results] == ["cuda", "cuda", "cpu", "cpu"]
    assert asr_devices == ["cuda", "cpu"]


@pytest.fixture
def cpu_worker(monkeypatch):
    # Run the standalone worker in isolation with no CUDA API available.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    torch = SimpleNamespace(
        __version__="test", inference_mode=lambda: lambda fn: fn, float32="fp32"
    )
    transformers = MagicMock(__version__="test")
    for name, module in dict(
        torch=torch,
        transformers=transformers,
        contract=contract,
        recovery=recovery,
        soundfile=MagicMock(),
    ).items():
        monkeypatch.setitem(sys.modules, name, module)
    processor = transformers.AutoProcessor.from_pretrained.return_value
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained.return_value
    model.eval.return_value = model
    model.to.return_value = model
    model.device, model.dtype = "cpu", "fp32"
    model.generation_config.eos_token_id = 2
    model.generate.return_value.sequences.tolist.return_value = [[2]]
    processor.decode.return_value = ["test"]
    processor.align_word_timestamps.return_value = [dict(alignment_error=False, unaligned_words=[])]
    run = runpy.run_path(str(runtime.PACKAGE / "worker.py"))["run"]
    return run, torch, transformers, model, processor


def test_cpu_worker_uses_fp32_without_cuda(cpu_worker):
    run, torch, transformers, model, _ = cpu_worker
    stats = run(dict(device="cpu", model_path="model", probe=True))
    transformers.AutoModelForSpeechSeq2Seq.from_pretrained.assert_called_once_with(
        "model", dtype=torch.float32, local_files_only=True
    )
    model.to.assert_called_once_with("cpu")
    assert stats["device"] == "cpu" and stats["gpu"] is None and stats["peak_bytes"] == 0
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    with pytest.raises(RuntimeError, match="native BF16"):
        run(dict(device="cuda", model_path="model", probe=True))


def test_live_batch_progress_keeps_original_chunk_numbers_on_retry(cpu_worker, monkeypatch):
    import numpy as np

    run, _, _, model, processor = cpu_worker
    events = []
    monkeypatch.setitem(run.__globals__, "emit", lambda *event: events.append(event))
    sys.modules["soundfile"].read.return_value = np.zeros(48000), 16000
    model.generate.return_value.sequences.tolist.side_effect = [[[2], [2]], [[2]], [[2]]]
    processor.decode.side_effect = [["first", "echo " * 12], ["last"], ["second"]]
    timing = dict(alignment_error=False, unaligned_words=[])
    processor.align_word_timestamps.side_effect = [[timing, timing], [timing], [timing]]
    result = run(
        dict(
            device="cpu",
            model_path="model",
            audio="test.wav",
            bounds=[[0, 16000], [16000, 32000], [32000, 48000]],
            language="en",
            batch_size=2,
        )
    )
    assert result["texts"] == ["first", "second", "last"]
    assert events == [
        ("batch", 2, 3),
        ("decoded", 1, 3),
        ("decoded", 2, 3),
        ("start", 3, 3),
        ("decoded", 3, 3),
        ("retry", 2, 3),
    ]


def test_management_device_options(monkeypatch):
    from segmentwright.scribe import local_management

    calls = []
    monkeypatch.setattr(runtime, "install", lambda *, device: calls.append(("install", device)))
    monkeypatch.setattr(runtime, "doctor", lambda *, device: calls.append(("doctor", device)))
    assert local_management.integrated_main(["install", "cohere", "--device", "cpu"]) == 0
    assert local_management.main(["doctor", "--preset", "cohere", "--device", "cuda"]) == 0
    assert calls == [("install", "cpu"), ("doctor", "cuda")]
    with pytest.raises(SystemExit):
        local_management.integrated_main(["install", "kanaria", "--device", "cuda"])


def test_cpu_integrity_failure_points_to_the_right_install(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    activate("cpu", "active-cpu.json", runtime.profile(device="cpu"))
    with pytest.raises(RuntimeError, match=r"integrity check failed.*--device cpu"):
        runtime.load_installation("cpu")


@pytest.mark.parametrize("language", CODES)
def test_worker_language_reaches_decoding_alignment_and_retry(cpu_worker, language):
    import numpy as np

    run, _, _, model, processor = cpu_worker
    sys.modules["soundfile"].read.return_value = np.zeros(16000), 16000
    processor.decode.side_effect = [["go " * 12], ["ok"]]
    result = run(
        dict(
            device="cpu",
            model_path="model",
            audio="test.wav",
            bounds=[[0, 16000]],
            language=language,
            batch_size=1,
        )
    )
    assert result["texts"] == ["ok"]
    for fn in (processor.apply_transcription_request, processor.align_word_timestamps):
        assert [call.kwargs["language"] for call in fn.call_args_list] == [language, language]
    assert model.generate.call_args_list[1].kwargs["no_repeat_ngram_size"] == 4


@pytest.mark.parametrize(
    ("device", "signature"),
    [
        ("cuda", "15e6b249b1cd5a7686af8acdb8b0dc494e095cb1f6765d3161644a3bf9e9c71d"),
        ("cpu", "d74013a7f5b412396b06b0b880d4d2768487540cc06401f083e3f42f63e48ce8"),
    ],
)
def test_existing_installation_before_language_expansion(tmp_path, monkeypatch, device, signature):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "verify", lambda path, build: None)
    assert runtime.profile(device=device, before_languages=True) == signature
    marker = "active-cpu.json" if device == "cpu" else "active.json"
    directory = activate("existing", marker, signature)
    assert runtime.load_installation(device) == directory
