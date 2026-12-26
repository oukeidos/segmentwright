"""Standalone aligners with tiny synthetic snapshots and no ML runtime."""

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from segmentwright import alignment_models as weights
from segmentwright import models
from segmentwright.aligners.parakeet import ParakeetAlignerBackend
from segmentwright.aligners.timestamp import TimestampBackend
from segmentwright.config import COHERE_MODEL, LEGACY_ALIGNMENT_MODELS, NEMOTRON_MODEL


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "app"))
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "modelscope")
    for name in ("COHERE", "NEMOTRON"):
        monkeypatch.delenv(f"SEGMENTWRIGHT_{name}_MODEL", raising=False)
        monkeypatch.delenv(f"SEGMENTWRIGHT_{name}_PYTHON", raising=False)

    def synthetic(pin):
        return replace(
            pin,
            files={
                name: (len(name), hashlib.sha256(name.encode()).hexdigest()) for name in pin.files
            },
        )

    monkeypatch.setattr(weights, "_NEMOTRON", synthetic(weights._NEMOTRON))
    for name, pin in weights._PARAKEET.items():
        monkeypatch.setitem(weights._PARAKEET, name, synthetic(pin))
    calls = []

    def fetch(repo, revision, filename, destination, sha256, *, size):
        assert sha256 == hashlib.sha256(filename.encode()).hexdigest()
        assert size == len(filename)
        calls.append((repo, revision, filename))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(filename)
        return destination

    monkeypatch.setattr(weights.source, "download_ms", fetch)
    return calls


@pytest.fixture
def nemo(monkeypatch):
    model = SimpleNamespace(decoder=SimpleNamespace(num_classes=3), eval=lambda: None)
    model.to = lambda device: model
    loader = Mock()
    loader.restore_from.return_value = loader.from_pretrained.return_value = model
    asr = SimpleNamespace(models=SimpleNamespace(ASRModel=loader))
    libraries = SimpleNamespace(asr=asr)
    functional = SimpleNamespace(forced_align=None, merge_tokens=None)
    modules = {
        "nemo": SimpleNamespace(collections=libraries),
        "nemo.collections": libraries,
        "nemo.collections.asr": asr,
        "torch": SimpleNamespace(device=str),
        "torchaudio": SimpleNamespace(functional=functional),
        "torchaudio.functional": functional,
        "torchcodec.decoders": SimpleNamespace(AudioDecoder=None),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return loader


@pytest.mark.parametrize("languages", [("en",), ("ja",), ()])
def test_prepare_parakeet_and_load_without_source(downloads, nemo, monkeypatch, languages):
    weights.prepare("parakeet", languages)
    monkeypatch.delenv("SEGMENTWRIGHT_MODEL_SOURCE")
    for language in languages or LEGACY_ALIGNMENT_MODELS:
        name = LEGACY_ALIGNMENT_MODELS[language]
        checkpoint = weights.parakeet_path(name)
        assert checkpoint.is_file() and checkpoint.suffix == ".nemo"
        pin = weights._PARAKEET[name]
        assert (pin.repo, pin.revision, checkpoint.name) in downloads
        backend = ParakeetAlignerBackend(device="cpu", model_name=name, language=language)
        backend.load()
        nemo.restore_from.assert_called_with(restore_path=str(checkpoint), map_location="cpu")
        assert backend.model_name == name
    assert len(downloads) == len(languages or LEGACY_ALIGNMENT_MODELS)
    nemo.from_pretrained.assert_not_called()


@pytest.mark.parametrize("name", ["custom/checkpoint", LEGACY_ALIGNMENT_MODELS["en"]])
def test_parakeet_default_loader_is_unchanged(downloads, nemo, monkeypatch, name):
    monkeypatch.delenv("SEGMENTWRIGHT_MODEL_SOURCE")
    ParakeetAlignerBackend(device="cpu", model_name=name, language="en").load()
    nemo.from_pretrained.assert_called_once_with(model_name=name, map_location="cpu")
    nemo.restore_from.assert_not_called()
    assert not downloads


def test_reject_unknown_or_corrupt_parakeet_without_fallback(downloads, nemo):
    with pytest.raises(ValueError, match="ModelScope"):
        ParakeetAlignerBackend(device="cpu", model_name="custom/checkpoint").load()
    checkpoint = weights.parakeet_path(LEGACY_ALIGNMENT_MODELS["ja"])
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="integrity"):
        ParakeetAlignerBackend(device="cpu").load()
    assert len(downloads) == 1
    nemo.from_pretrained.assert_not_called()
    nemo.restore_from.assert_not_called()


@pytest.mark.parametrize("setup", [True, False])
def test_nemotron_worker_uses_verified_snapshot(downloads, monkeypatch, setup):
    worker = TimestampBackend("cpu", NEMOTRON_MODEL, "en")
    variable = "SEGMENTWRIGHT_NEMOTRON_MODEL"
    assert variable not in worker._runtime()[1]
    assert not downloads
    if setup:
        weights.prepare("nemotron", ())
        monkeypatch.delenv("SEGMENTWRIGHT_MODEL_SOURCE")
    env = worker._runtime(load=True)[1]
    directory = Path(env[variable])
    assert directory.is_dir() and directory.parent.name == "nemotron-fa-ultra"
    pin = weights._NEMOTRON
    assert sorted(downloads) == sorted((pin.repo, pin.revision, name) for name in pin.files)
    assert len(downloads) == 7
    if not setup:
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    (directory / "config.json").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="integrity"):
        worker._runtime(load=True)


def test_nemotron_local_override_wins_without_download(downloads, tmp_path, monkeypatch):
    variable = "SEGMENTWRIGHT_NEMOTRON_MODEL"
    monkeypatch.setenv(variable, str(tmp_path))
    worker = TimestampBackend("cpu", NEMOTRON_MODEL, "ja")
    weights.prepare("nemotron", ("ja",))
    assert worker._runtime(load=True)[1][variable] == str(tmp_path)
    monkeypatch.setenv(variable, "unavailable/remote-id")
    with pytest.raises(RuntimeError, match="local"):
        worker._runtime(load=True)
    assert not downloads


def test_cohere_installs_only_on_load_and_fails_closed(downloads, tmp_path, monkeypatch):
    worker = TimestampBackend("cpu", COHERE_MODEL, "ja")
    install = Mock(side_effect=[tmp_path, None])
    monkeypatch.setattr(models, "install_cohere", install)
    monkeypatch.setattr(models, "shared_cohere", Mock(return_value=None))
    assert "SEGMENTWRIGHT_COHERE_MODEL" not in worker._runtime()[1]
    install.assert_not_called()
    env = worker._runtime(load=True)[1]
    assert env["SEGMENTWRIGHT_COHERE_MODEL"] == str(tmp_path)
    assert env["HF_HUB_OFFLINE"] == "1"
    install.assert_called_once_with()
    with pytest.raises(RuntimeError, match="local"):
        worker._runtime(load=True)
    assert not downloads
