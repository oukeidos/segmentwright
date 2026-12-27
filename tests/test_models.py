"""Exercise the model CLI without relying on a local GPU or production weights."""

import hashlib
from pathlib import Path

import pytest

from segmentwright import models


@pytest.fixture(autouse=True)
def isolated_shared_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))


def pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "args",
    [
        ["install"],
        ["install", "--source", "unused"],
        ["install", "--github"],
        ["verify", "--model-dir", "unused"],
        ["verify", "ja-integrated"],
        ["status", "--external"],
        ["verify", "--model-source", "huggingface"],
    ],
)
def test_invalid_and_removed_options_fail_before_model_access(args, monkeypatch):
    monkeypatch.setattr(models, "_run", lambda *_: pytest.fail("unexpected model access"))
    with pytest.raises(SystemExit) as error:
        models.cli(args)
    assert error.value.code == 2


@pytest.mark.parametrize("data", [b"no", b"bad", None])
def test_reject_tampered_shared_audio_copy_without_publishing(data, tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    monkeypatch.setitem(models.FILES, "vad", {"weight": pin(b"ok")})
    if data is not None:
        (source / "weight").write_bytes(data)
    with pytest.raises(ValueError):
        models._install(source, target, "vad")
    assert list(tmp_path.iterdir()) == [source]


def test_external_overrides(tmp_path, monkeypatch):
    cohere, nemotron, vad, moss = [
        tmp_path / name for name in ("cohere", "nemotron", "vad", "moss")
    ]
    monkeypatch.setenv("SEGMENTWRIGHT_MOSS_MODEL", str(moss))
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_MODEL", str(cohere))
    monkeypatch.setenv("SEGMENTWRIGHT_DIARIZATION_MODEL", str(nemotron))
    monkeypatch.setenv("SEGMENTWRIGHT_NEMOTRON_MODEL", "/different/aligner")
    dirs = models.external_paths(vad)
    assert dirs == {"cohere": cohere, "nemotron": nemotron, "vad": vad, "moss": moss}
    for name, directory in dirs.items():
        monkeypatch.setitem(models.FILES, name, {"weight": pin(b"v1")})
        directory.mkdir()
        (directory / "weight").write_bytes(b"v1")
    assert models.verify_external(vad) == dirs
    (nemotron / "weight").write_bytes(b"v2")
    with pytest.raises(ValueError, match="Invalid nemotron"):
        models.verify_external(vad)


def test_external_install_is_explicit_pinned_and_reuses_snapshots(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(models.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.delenv("SEGMENTWRIGHT_COHERE_MODEL", raising=False)
    monkeypatch.delenv("SEGMENTWRIGHT_MOSS_MODEL", raising=False)
    monkeypatch.delenv("SEGMENTWRIGHT_DIARIZATION_MODEL", raising=False)
    for name in models.SOURCES:
        monkeypatch.setitem(models.FILES, name, {"weight": pin(b"v1")})

    calls = []

    def fake_download(*, repo_id, revision, allow_patterns):
        calls.append((repo_id, revision))
        assert len(revision) == 40
        assert allow_patterns in (["VAD/weight"], ["weight"])
        folder = Path(tmp_path / "hub" / ("models--" + repo_id.replace("/", "--")))
        snapshot = folder / "snapshots" / revision
        file = snapshot / allow_patterns[0]
        file.parent.mkdir(parents=True)
        file.write_bytes(b"v1")
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    vad = tmp_path / "vad"
    assert models.cli(["status", "--firered-vad-model-dir", str(vad)]) == 0
    assert "Missing" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Invalid cohere"):
        models.verify_external(vad)
    assert not calls
    args = ["install", "--external", "--firered-vad-model-dir", str(vad)]
    assert models.cli(args) == 0
    assert models.cli(args) == 0
    assert sorted(calls) == sorted(models.SOURCES.values())
    assert (vad / "weight").read_bytes() == b"v1"
    assert models.verify_external(vad) == models.external_paths(vad)


def test_shared_weights_override_snapshot_but_respect_user_paths(tmp_path, monkeypatch):
    from segmentwright.shared_weights import publish

    for var in ["SEGMENTWRIGHT_COHERE_MODEL", "SEGMENTWRIGHT_DIARIZATION_MODEL"]:
        monkeypatch.delenv(var, raising=False)
    original = tmp_path / "weights"
    original.write_bytes(b"pinned")
    for group in ("cohere", "nemotron"):
        monkeypatch.setitem(models.FILES, group, {"weight": pin(b"pinned")})
        shared = publish(group, {"weight": pin(b"pinned")[1]}, lambda _: original)
        assert models.external_paths()[group] == shared
        assert original.samefile(shared / "weight")
    assert models.shared_cohere() == models.external_paths()["cohere"]
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_MODEL", str(tmp_path / "custom"))
    assert models.external_paths()["cohere"] == tmp_path / "custom"
    original.write_bytes(b"wrong!")
    with pytest.raises(ValueError, match="SHA-256"):
        models.shared_cohere()


def test_shared_publish_rejects_corruption_and_uses_entire_manifest(tmp_path):
    from segmentwright.shared_weights import cache_path, publish

    hashes = {"one": pin(b"expected")[1]}
    assert cache_path("cohere", hashes) != cache_path("cohere", {**hashes, "two": "different"})
    invalid = tmp_path / "bad"
    invalid.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="integrity"):
        publish("cohere", hashes, lambda _: invalid)
    assert not cache_path("cohere", hashes).exists()
