"""Exercise worker installation with synthetic uv output. No packages are downloaded."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from segmentwright import alignment_models as weights
from segmentwright import setup_runtime as runtime
from segmentwright.aligners.timestamp import TimestampBackend
from segmentwright.config import COHERE_MODEL


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path / "app"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared weights"))
    monkeypatch.delenv("SEGMENTWRIGHT_MODEL_SOURCE", raising=False)
    for variables in runtime._OVERRIDES.values():
        for variable in variables:
            monkeypatch.delenv(variable, raising=False)
    return tmp_path / "app/alignment-runtimes"


@pytest.fixture
def commands(monkeypatch):
    commands = []

    def run(args, **kwargs):
        if args[0] == "uv":
            assert kwargs["check"]
            commands.append(args)
            if args[1] == "venv":
                python = Path(args[-1]) / "bin/python"
                python.parent.mkdir(parents=True)
                python.touch()
            elif "--target" in args:
                directory = Path(args[args.index("--target") + 1])
                (directory / "transformers").mkdir(parents=True)
                dictionary = directory / "unidic_lite/dicdir/sys.dic"
                dictionary.parent.mkdir(parents=True)
                dictionary.touch()
        else:
            assert args[1] == "-IB"
            assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runtime.subprocess, "run", run)
    return commands


@pytest.mark.parametrize(
    ("name", "device", "backend", "target"),
    [
        ("audio", "cpu", None, "cohere/lib"),
        ("moss", "cuda", None, "moss/lib"),
        ("cohere", "cpu", "cpu", "cohere/venv/bin/python"),
        ("nemotron", "cuda", "cu130", "nemotron/venv/bin/python"),
        ("udmono", "cpu", "cpu", "udmono/bin/python"),
        ("udmono", "cuda", "cu130", "udmono-cuda/bin/python"),
    ],
)
def test_install_and_reuse(tmp_path, isolated, commands, name, device, backend, target):
    base = tmp_path / "home/.cache/segmentwright" if name == "udmono" else isolated
    path = base / target
    assert runtime.runtime_path(name, device=device) == path
    assert not runtime.runtime_ready(name, device=device)
    assert not base.exists()
    assert runtime.install_runtime(name, device=device) == path
    assert runtime.runtime_ready(name, device=device)
    assert runtime.install_runtime(name, device=device) == path
    pip = commands[-1]
    assert pip[:4] == ["uv", "pip", "install", "--python"]
    suffix = f"-{device}" if backend else ""
    assert pip[-3:] == ["--require-hashes", "-r", str(runtime._SPECS / f"{name}{suffix}.lock")]
    assert Path(pip[-1]).is_file()
    assert ("--no-deps" in pip) == (name == "moss")
    if name in ("audio", "moss"):
        assert len(commands) == 1
        assert pip[4] == runtime.sys.executable
        assert "--target" in pip
    else:
        assert len(commands) == 2
        assert commands[0][:-1] == ["uv", "venv", "--relocatable", "--python", "3.12"]
        assert Path(pip[4]) == Path(commands[0][-1]) / "bin/python"
    if backend:
        assert pip[pip.index("--torch-backend") + 1] == backend
    else:
        assert "--torch-backend" not in pip


@pytest.mark.parametrize(
    ("name", "variable"),
    [
        ("audio", "SEGMENTWRIGHT_AUDIO_LIB"),
        ("audio", "SEGMENTWRIGHT_JA_COHERE_LIB"),
        ("cohere", "SEGMENTWRIGHT_COHERE_PYTHON"),
        ("nemotron", "SEGMENTWRIGHT_NEMOTRON_PYTHON"),
        ("udmono", "SEGMENTWRIGHT_UDMONO_PYTHON"),
    ],
)
def test_invalid_explicit_path_is_never_written(
    tmp_path, isolated, commands, monkeypatch, name, variable
):
    external = tmp_path / "external"
    monkeypatch.setenv(variable, str(external))
    assert runtime.runtime_path(name) == external
    with pytest.raises(RuntimeError, match=variable):
        runtime.install_runtime(name)
    assert not commands and not external.exists() and not isolated.exists()


def test_audio_override_prefers_shared_name_and_falls_back_when_empty(
    tmp_path, isolated, commands, monkeypatch
):
    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setenv("SEGMENTWRIGHT_JA_COHERE_LIB", str(old))
    monkeypatch.setenv("SEGMENTWRIGHT_AUDIO_LIB", str(new))
    assert runtime.runtime_path("audio") == new
    with pytest.raises(RuntimeError, match="SEGMENTWRIGHT_AUDIO_LIB"):
        runtime.install_runtime("audio")
    monkeypatch.setenv("SEGMENTWRIGHT_AUDIO_LIB", "")
    assert runtime.runtime_path("audio") == old
    with pytest.raises(RuntimeError, match="SEGMENTWRIGHT_JA_COHERE_LIB"):
        runtime.install_runtime("audio")
    assert not commands and not isolated.exists()


def test_legacy_cohere_worker_and_audio_upgrade(isolated, commands, monkeypatch):
    root = isolated / "cohere"
    python = root / "bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    site = root / "lib/python3.12/site-packages"
    site.mkdir(parents=True)
    model = root / "model"
    model.mkdir()
    monkeypatch.delenv("SEGMENTWRIGHT_COHERE_MODEL", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert runtime.install_runtime("cohere") == python
    assert not commands
    assert runtime.install_runtime("audio") == root / "overlay"
    assert runtime.runtime_path("audio") == root / "overlay"
    assert site.is_dir() and model.is_dir() and python.is_file()
    backend = TimestampBackend("cpu", COHERE_MODEL, "en")
    executable, env = backend._runtime()
    assert executable == str(python)
    assert env["PYTHONPATH"] == str(root / "lib")
    assert env["SEGMENTWRIGHT_COHERE_MODEL"] == str(model)


@pytest.mark.parametrize("order", [("cohere", "audio"), ("audio", "cohere")])
def test_standalone_avoids_overlay_in_both_install_orders(isolated, commands, monkeypatch, order):
    root = isolated / "cohere"
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_MODEL", str(root / "model"))
    for name in order:
        runtime.install_runtime(name)
    assert (root / "lib/transformers").is_dir()
    backend = TimestampBackend("cpu", COHERE_MODEL, "ja")
    executable, env = backend._runtime()
    assert executable == str(root / "venv/bin/python")
    assert "PYTHONPATH" not in env
    custom = root / "custom/python"
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_PYTHON", str(custom))
    assert backend._runtime()[0] == str(custom)


@pytest.mark.parametrize("failure", ["uv", "probe", "rename"])
def test_failure_keeps_previous_runtime(isolated, commands, monkeypatch, failure):
    lib = isolated / "moss/lib"
    lib.mkdir(parents=True)
    old = lib / "old.txt"
    old.write_text("existing")
    launch = runtime.subprocess.run
    rename = Path.rename

    def fail_install(args, **kwargs):
        if failure == "uv":
            raise subprocess.CalledProcessError(2, args)
        if failure == "probe" and args[0] != "uv":
            return SimpleNamespace(returncode=1, stderr="missing import")
        return launch(args, **kwargs)

    def fail_publish(path, destination):
        if failure == "rename" and path.name == "new":
            raise OSError("could not publish")
        return rename(path, destination)

    monkeypatch.setattr(runtime.subprocess, "run", fail_install)
    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(RuntimeError, match="moss"):
        runtime.install_runtime("moss")
    assert old.read_text() == "existing"
    assert not (lib / "transformers").exists()
    assert [p for p in lib.parent.iterdir() if p.is_dir()] == [lib]


def test_refuse_to_replace_link(isolated, commands, tmp_path):
    lib = isolated / "moss/lib"
    lib.parent.mkdir(parents=True)
    lib.symlink_to(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="symlink"):
        runtime.install_runtime("moss")
    assert lib.is_symlink()
    assert not commands


def test_invalid_selection_is_rejected_before_any_writes(isolated, commands):
    with pytest.raises(ValueError, match="Unknown runtime"):
        runtime.install_runtime("../other")
    with pytest.raises(ValueError, match="device"):
        runtime.install_runtime("udmono", device="other")
    assert not commands and not isolated.exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_modelscope_wheel_replaces_only_locked_url(isolated, commands, monkeypatch, device):
    original = runtime._SPECS / f"nemotron-{device}.lock"
    spec = original.read_text()
    wheel_url = (runtime._SPECS / "nemotron.txt").read_text().splitlines()[0].split(" @ ")[1]
    assert f"--hash=sha256:{weights._WHEEL_SHA}" in spec

    def fetch(repo, revision, filename, destination, sha256, *, size):
        assert (repo, revision) == (weights._NEMOTRON.repo, weights._NEMOTRON.revision)
        assert filename == f"companion/dist/{weights._WHEEL}"
        assert sha256 == weights._WHEEL_SHA and size == weights._WHEEL_SIZE
        return destination

    monkeypatch.setattr(weights.source, "download_ms", fetch)
    run = runtime.subprocess.run

    def inspect_lock(args, **kwargs):
        if args[:2] == ["uv", "pip"]:
            assert args[-3:-1] == ["--require-hashes", "-r"]
            local = Path(args[-1]).read_text()
            assert local == spec.replace(wheel_url, weights._wheel_path().as_uri())
            assert "huggingface.co/" not in local
        return run(args, **kwargs)

    monkeypatch.setattr(runtime.subprocess, "run", inspect_lock)
    with weights.source.using_model_source("modelscope"):
        runtime.install_runtime("nemotron", device=device)
    assert not Path(commands[-1][-1]).exists()
    assert original.read_text() == spec


def test_offline_wheel_probe_rechecks_digest_with_no_source(isolated, monkeypatch):
    data = b"synthetic wheel"
    monkeypatch.setattr(weights, "_WHEEL_SHA", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(weights, "_WHEEL_SIZE", len(data))
    wheel = weights._wheel_path()
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(data)
    python = runtime.runtime_path("nemotron")
    python.parent.mkdir(parents=True)
    python.touch()

    def probe(args, **kwargs):
        assert args[1] == "-IB"
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        valid = args[6:] == [wheel.as_uri()]
        return SimpleNamespace(returncode=0 if valid else 1, stderr="bad wheel")

    monkeypatch.setattr(runtime.subprocess, "run", probe)
    assert runtime.runtime_ready("nemotron")
    wheel.write_bytes(data.upper())
    assert not runtime.runtime_ready("nemotron")


def test_probe_accepts_only_upstream_or_verified_local_wheel(tmp_path, monkeypatch):
    wheel_url = (tmp_path / weights._WHEEL).as_uri()
    spec = (runtime._SPECS / "nemotron.txt").read_text().splitlines()
    upstream_url = spec[0].split(" @ ")[1]
    versions = dict(line.split("==") for line in spec[1:])
    metadata = {}

    def distribution(name):
        if name == "nemotron-fa-ultra":
            return SimpleNamespace(read_text=lambda _: json.dumps(metadata))
        return SimpleNamespace(version=versions[name])

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    for name in ("torch", "soundfile", "regex", "nemotron_fa_ultra"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fugashi", SimpleNamespace(Tagger=lambda: None))
    for installed_url in (upstream_url, wheel_url):
        metadata["url"] = installed_url
        runtime._probe("nemotron", "cpu", tmp_path, wheel_url)
    for installed_url in ("https://example.org/model.whl", "file:///unverified/model.whl"):
        metadata["url"] = installed_url
        with pytest.raises(RuntimeError, match="Expected nemotron-fa-ultra"):
            runtime._probe("nemotron", "cpu", tmp_path, wheel_url)
        with pytest.raises(RuntimeError, match="Expected nemotron-fa-ultra"):
            runtime._probe("nemotron", "cpu", tmp_path, installed_url)
