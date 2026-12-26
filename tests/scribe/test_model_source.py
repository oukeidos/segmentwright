"""Offline ASR installation checks with synthetic model files and no worker processes."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import huggingface_hub
import pytest

from segmentwright import model_source, shared_weights
from segmentwright.scribe.cohere import runtime as cohere
from segmentwright.scribe.haas import runtime as haas
from segmentwright.scribe.kanaria import runtime as kanaria
from segmentwright.scribe.local import runtime as granite
from segmentwright.scribe.local_management import integrated_main


@pytest.mark.parametrize("action", ["doctor", "share"])
def test_model_source_is_install_only(action, capsys):
    with pytest.raises(SystemExit) as exc:
        integrated_main([action, "cohere", "--model-source", "modelscope"])
    assert exc.value.code == 2
    assert "--model-source" in capsys.readouterr().err


@pytest.mark.parametrize(("preset", "runtime"), [("kanaria", kanaria), ("granite", granite)])
def test_unsupported_preset_rejected_before_install(monkeypatch, capsys, preset, runtime):
    calls = []
    monkeypatch.setattr(runtime, "install", lambda: calls.append(model_source.model_source()))
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "modelscope")
    for options in ([], ["--model-source", "modelscope"]):
        with pytest.raises(SystemExit) as exc:
            integrated_main(["install", preset, *options])
        assert exc.value.code == 2
        assert f"ModelScope has no verified download for {preset}" in capsys.readouterr().err
    assert calls == []
    assert integrated_main(["install", preset, "--model-source", "huggingface"]) == 0
    assert calls == ["huggingface"]
    assert model_source.model_source() == "modelscope"


def test_offline_actions_ignore_install_source(monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "invalid")
    monkeypatch.setattr(cohere, "doctor", lambda: {})
    monkeypatch.setattr(cohere, "install", lambda: pytest.fail("unexpected install"))
    assert integrated_main(["doctor", "cohere"]) == 0
    with pytest.raises(SystemExit) as exc:
        integrated_main(["install", "cohere"])
    assert exc.value.code == 2


def _hash(name):
    return hashlib.sha256(name.encode()).hexdigest()


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.delenv("SEGMENTWRIGHT_COHERE_MODEL", raising=False)
    monkeypatch.delenv("SEGMENTWRIGHT_DIARIZATION_MODEL", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "modelscope")
    monkeypatch.delenv("SEGMENTWRIGHT_SCRIBE_COHERE_MODEL_DIR", raising=False)
    for runtime in (haas, cohere):
        monkeypatch.setattr(runtime, "execute", lambda *a, **kw: None)
        monkeypatch.setattr(runtime, "probe", lambda *a: {})
        monkeypatch.setattr(runtime.shutil, "which", lambda name: "uv")
    monkeypatch.setattr(haas, "MODEL_SHA256", _hash(haas.MODEL_FILE))
    for hashes in (haas.DIAR_FILES, cohere.MODEL["sha256"], cohere.VAD_HASHES):
        for name in hashes:
            monkeypatch.setitem(hashes, name, _hash(name))

    calls = []

    def receive(url, stream, label, size):
        parts = urlsplit(url)
        assert parts.hostname == "modelscope.cn"
        repo = parts.path.removeprefix("/api/v1/models/").removesuffix("/repo")
        query = parse_qs(parts.query)
        filename = query["FilePath"][0]
        calls.append((repo, query["Revision"][0], filename))
        name = filename.removeprefix("VAD/")
        stream.write(name.encode())
        return _hash(name)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected Hugging Face request")

    monkeypatch.setattr(model_source, "_receive", receive)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unexpected)
    return calls


@pytest.mark.parametrize("preset", ["cohere", "haas-ja"])
def test_modelscope_installs_pinned_weights_and_vad(downloads, preset):
    vad = [(*granite.MODELS["vad"], f"VAD/{name}") for name in cohere.VAD_HASHES]
    if preset == "cohere":
        assert (
            integrated_main(["install", preset, "--device", "cpu", "--model-source", "modelscope"])
            == 0
        )
        marker = json.loads((cohere.root() / "active-cpu.json").read_text())
        target = cohere.root() / "installs" / marker["id"] / "model"
        group, hashes = "cohere", cohere.MODEL["sha256"]
        expected = [(cohere.MODEL_REPO, cohere.MODEL_REVISION, name) for name in hashes]
    else:
        assert integrated_main(["install", preset]) == 0
        marker = json.loads((haas.root() / "active.json").read_text())
        target = Path(marker["directory"]) / "models/diarization"
        group, hashes = "nemotron", haas.DIAR_FILES
        expected = [(haas.MODEL_REPO, haas.MODEL_REVISION, haas.MODEL_FILE)]
        expected += [(haas.DIAR_REPO, haas.DIAR_REVISION, name) for name in hashes]
    assert sorted(downloads) == sorted(
        (*model_source.ms_repository(repo, revision), name)
        for repo, revision, name in expected + vad
    )
    cache = shared_weights.cache_path(group, hashes)
    assert all((target / name).samefile(cache / name) for name in hashes)


def test_local_cohere_override_only_fetches_vad(downloads, tmp_path, monkeypatch):
    local = tmp_path / "provided"
    for name in cohere.MODEL["sha256"]:
        path = local / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_COHERE_MODEL_DIR", str(local))
    cohere.install("cpu")
    vad = model_source.ms_repository(*granite.MODELS["vad"])
    assert downloads == [(*vad, f"VAD/{name}") for name in cohere.VAD_HASHES]


def test_failed_modelscope_vad_keeps_previous_activation(downloads, monkeypatch):
    marker = haas.root() / "active.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("unchanged")
    monkeypatch.setitem(haas.FIRERED_VAD_HASHES, "cmvn.ark", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch.*cmvn.ark"):
        haas.install()
    assert marker.read_text() == "unchanged"


def test_default_haas_uses_original_huggingface_revisions(downloads, tmp_path, monkeypatch):
    monkeypatch.delenv("SEGMENTWRIGHT_MODEL_SOURCE")
    calls = []

    def download(repo, name, *, revision):
        calls.append((repo, revision, name))
        path = tmp_path / Path(name).name
        path.write_bytes(path.name.encode())
        return path

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    haas.install()
    assert not downloads
    assert calls == [
        (haas.MODEL_REPO, haas.MODEL_REVISION, haas.MODEL_FILE),
        *((haas.DIAR_REPO, haas.DIAR_REVISION, name) for name in haas.DIAR_FILES),
        *((*granite.MODELS["vad"], f"VAD/{name}") for name in haas.FIRERED_VAD_HASHES),
    ]


def test_vad_cache_reused_by_worker_and_automatic_download(downloads, tmp_path):
    from segmentwright import model_download
    from segmentwright.scribe.weight_install import install_vad

    install_vad(tmp_path / "worker", cohere.VAD_HASHES)
    assert len(downloads) == 2
    directory = tmp_path / "standalone"
    with pytest.raises(FileNotFoundError):
        model_download.ensure_vad_directory(directory, auto_download=False)
    assert model_download.ensure_vad_directory(directory, auto_download=True) == directory
    manifest = json.loads((directory / "download_manifest.json").read_text())
    assert manifest["tool"] == "modelscope.cn"
    assert manifest["revision"] == model_source.ms_repository(*granite.MODELS["vad"])[1]
    (directory / "cmvn.ark").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="integrity"):
        model_download.ensure_vad_directory(directory, auto_download=True)
    assert len(downloads) == 2


def test_worker_reuses_existing_editor_snapshot_during_first_install(downloads):
    local = Path(sys.prefix) / "alignment-runtimes/cohere/model"
    for name in cohere.MODEL["sha256"]:
        path = local / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    cohere.install("cpu")
    assert len(downloads) == 2
    assert all(filename.startswith("VAD/") for _, _, filename in downloads)
