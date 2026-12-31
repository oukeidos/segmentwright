import errno
import hashlib

import huggingface_hub
import pytest

from segmentwright import shared_weights
from segmentwright.cli import main
from segmentwright.scribe.cohere import runtime as cohere
from segmentwright.scribe.weight_install import install_weights, share_active


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "home"))
    source = tmp_path / "input"
    source.mkdir()
    (source / "weight").write_bytes(b"tested")
    return source, {"weight": hashlib.sha256(b"tested").hexdigest()}


@pytest.mark.parametrize("group", ["cohere", "nemotron"])
def test_install_reuses_matching_files_across_revisions(group, weights, tmp_path, monkeypatch):
    source, hashes = weights

    def offline(*a, **kw):
        pytest.fail("unexpected download")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    install_weights(tmp_path / "a", group, hashes, "repo", "A", local=source)
    install_weights(tmp_path / "b", group, hashes, "repo", "B")
    assert (tmp_path / "b/weight").samefile(tmp_path / "a/weight")
    (tmp_path / "a/weight").write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="integrity"):
        install_weights(tmp_path / "bad", group, hashes, "repo", "B")
    assert not (tmp_path / "bad").exists()


def test_cross_device_copy_and_missing_source(weights, tmp_path, monkeypatch):
    source, hashes = weights

    def cross_device(*a):
        raise OSError(errno.EXDEV, "separate volumes")

    monkeypatch.setattr(shared_weights.os, "link", cross_device)
    install_weights(tmp_path / "a", "cohere", hashes, "repo", "rev", local=source)
    assert not (tmp_path / "a/weight").samefile(source / "weight")
    assert (tmp_path / "a/weight").read_bytes() == b"tested"
    with pytest.raises(FileNotFoundError):
        install_weights(tmp_path / "b", "cohere", hashes, "repo", "rev", local=source / "missing")


def test_offline_share_existing_installation(weights, tmp_path, monkeypatch):
    source, hashes = weights
    monkeypatch.setitem(cohere.MODEL, "sha256", hashes)
    monkeypatch.setattr(cohere, "load_installation", lambda: tmp_path)
    directory, group = tmp_path / "model", "cohere"
    directory.mkdir(parents=True)
    target = directory / "weight"
    target.write_bytes(b"tested")
    cache = shared_weights.publish(group, hashes, source.joinpath)
    assert main(["models", "asr", "share", "cohere"]) == 0
    assert target.samefile(cache / "weight")
    assert share_active("cohere")["linked"] == 1
    target.unlink()
    target.write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="integrity"):
        share_active("cohere")
    assert target.read_bytes() == b"wrong"
