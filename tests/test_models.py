"""Exercise the model CLI without relying on a local GPU or production weights."""

import hashlib
import os
from pathlib import Path

import pytest

from segmentwright import models


@pytest.fixture(autouse=True)
def isolated_shared_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))


def pin(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "installed"
    monkeypatch.setenv("SEGMENTWRIGHT_JA_MODEL_DIR", str(target))
    monkeypatch.setitem(models.FILES, models.MODEL, {"clock.joblib": pin(b"ok")})
    (source / "clock.joblib").write_bytes(b"ok")
    (source / "not-installed").touch()
    return source, target


def test_install_verify_and_rediscover(bundle, capsys):
    source, target = bundle
    with pytest.raises(ValueError, match="segmentwright models install"):
        models.require_model()
    assert models.require_model(source) == source
    args = ["install", models.MODEL, "--source", str(source)]
    assert models.cli(args) == 0
    assert {p.name for p in target.iterdir()} == {"clock.joblib"}
    assert models.cli(args) == 0
    assert models.cli(["verify", models.MODEL]) == 0
    assert models.require_model() == target
    assert models.verified_bytes(target, "clock.joblib") == b"ok"
    (target / "clock.joblib").write_bytes(b"no")
    with pytest.raises(ValueError, match="Invalid model file"):
        models.verified_bytes(target, "clock.joblib")
    assert models.cli(["verify", models.MODEL]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert models.cli(args) == 1  # never overwrite an existing cache, even a corrupt one
    assert (target / "clock.joblib").read_bytes() == b"no"


@pytest.mark.skipif(os.name != "posix", reason="POSIX cache permissions")
@pytest.mark.parametrize("github", [False, True])
def test_cache_shares_only_verified_read_only_files(bundle, monkeypatch, github):
    source, target = bundle
    monkeypatch.setattr(models, "_default_dir", lambda: target)
    previous = target.parent / "0.0.1"
    previous.mkdir()
    for name in ("clock.joblib", "different", "writable", "symlink"):
        (source / name).write_bytes(b"ok")
        monkeypatch.setitem(models.FILES[models.MODEL], name, pin(b"ok"))
        old = previous / name
        if name == "symlink":
            old.symlink_to(source / name)
        else:
            old.write_bytes(b"no" if name == "different" else b"ok")
            old.chmod(0o600 if name == "writable" else 0o400)

    def download(cmd, *, check):
        stage = Path(cmd[cmd.index("--dir") + 1])
        for name in models.FILES[models.MODEL]:
            (stage / name).write_bytes(b"ok")

    monkeypatch.setattr(models.subprocess, "run", download)
    args = ["--github"] if github else ["--source", str(source)]
    assert models.cli(["install", *args]) == 0
    for file in target.iterdir():
        assert file.read_bytes() == b"ok"
        assert not file.is_symlink() and not file.samefile(source / file.name)
        assert file.stat().st_mode & 0o777 == 0o400
        assert file.samefile(previous / file.name) == (file.name == "clock.joblib")
    (previous / "clock.joblib").unlink()
    assert models.require_model() == target


@pytest.mark.skipif(os.name != "posix", reason="POSIX cache permissions")
def test_cache_rejects_bad_source_even_with_good_previous_version(bundle, monkeypatch):
    source, target = bundle
    monkeypatch.setattr(models, "_default_dir", lambda: target)
    previous = target.parent / "0.0.1"
    previous.mkdir()
    old = previous / "clock.joblib"
    old.write_bytes(b"ok")
    old.chmod(0o400)
    (source / old.name).write_bytes(b"no")
    args = ["install", "--source", str(source)]
    assert models.cli(args) == 1 and not target.exists()
    (source / old.name).write_bytes(b"ok")

    def unsupported(*args, **kwargs):
        raise OSError("Hard links unavailable")

    monkeypatch.setattr(os, "link", unsupported)
    assert models.cli(args) == 0
    assert not (target / old.name).samefile(old)
    assert models.require_model() == target


@pytest.mark.parametrize("name", ["point-vocabulary.json", "decoder-settings.json"])
def test_private_metadata_required_and_checked_at_load(bundle, monkeypatch, name):
    source, target = bundle
    monkeypatch.setitem(models.FILES[models.MODEL], name, pin(b'["a"]'))
    args = ["install", "--source", str(source)]
    assert models.cli(args) == 1
    assert not target.exists()
    (source / name).write_bytes(b'["a"]')
    assert models.cli(args) == 0
    assert models.require_model() == target
    (target / name).write_bytes(b'["b"]')
    with pytest.raises(ValueError, match="Invalid model file"):
        models.verified_bytes(target, name)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        models.require_model()


@pytest.mark.parametrize("data", [b"no", b"bad", None])
def test_reject_tampered_bundle_without_publishing(data, bundle):
    source, target = bundle
    path = source / "clock.joblib"
    if data is None:
        path.unlink()
    else:
        path.write_bytes(data)
    before = set(target.parent.iterdir())
    assert models.cli(["install", "--source", str(source)]) == 1
    assert set(target.parent.iterdir()) == before


def test_missing_options_are_errors():
    for args in (["install"], ["verify", "--source", "bad"], ["status", "--external"]):
        with pytest.raises(SystemExit) as error:
            models.cli(args)
        assert error.value.code == 2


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

    from segmentwright.scribe.kanaria import runtime as kanaria

    state = tmp_path / "active.json"
    monkeypatch.setattr(kanaria, "root", lambda: tmp_path)
    monkeypatch.setattr(kanaria, "install", lambda: state.touch(exist_ok=False))
    monkeypatch.setattr(kanaria, "load_installation", lambda: state.stat())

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


def test_github_install_pinned_and_reused(bundle, monkeypatch):
    _, target = bundle
    calls = []

    def download(cmd, *, check):
        assert check and not target.exists()
        assert cmd[:7] == [
            "gh",
            "release",
            "download",
            f"v{models.VERSION}",
            "--repo",
            models.GITHUB_REPO,
            "--dir",
        ]
        assert cmd[8:] == ["--pattern", "clock.joblib"]
        (Path(cmd[7]) / "clock.joblib").write_bytes(b"ok")
        calls.append(cmd)

    monkeypatch.setattr(models.subprocess, "run", download)
    assert models.cli(["install", models.MODEL, "--github"]) == 0
    assert models.require_model() == target
    assert models.cli(["install", "--github"]) == 0
    (target / "clock.joblib").write_bytes(b"no")
    assert models.cli(["install", "--github"]) == 1
    assert len(calls) == 1


@pytest.mark.parametrize("failure", ["missing-gh", "access", "incomplete", "corrupt", "extra"])
def test_failed_github_install_leaves_no_files(bundle, monkeypatch, failure):
    _, target = bundle
    before = set(target.parent.iterdir())

    def download(cmd, *, check):
        if failure == "missing-gh":
            raise FileNotFoundError
        if failure == "access":
            raise models.subprocess.CalledProcessError(1, cmd)
        if failure == "incomplete":
            return
        stage = Path(cmd[7])
        (stage / "clock.joblib").write_bytes(b"no" if failure == "corrupt" else b"ok")
        if failure == "extra":
            (stage / "unexpected").touch()

    monkeypatch.setattr(models.subprocess, "run", download)
    assert models.cli(["install", "--github"]) == 1
    assert set(target.parent.iterdir()) == before


def test_github_requires_install_and_excludes_source(bundle):
    source, _ = bundle
    for args in (["verify", "--github"], ["install", "--source", str(source), "--github"]):
        with pytest.raises(SystemExit) as error:
            models.cli(args)
        assert error.value.code == 2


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
