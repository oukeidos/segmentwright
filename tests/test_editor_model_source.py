"""Use synthetic files and replace all transports before installing editor models."""

import hashlib
import sys

import pytest

from segmentwright import model_source, models
from segmentwright.models import catalog
from segmentwright.speech_syntax import text_models as text

PAYLOAD = b"ok"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "huggingface")
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SEGMENTWRIGHT_SPEECH_TEXT_MODELS", str(tmp_path / "text"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    for key in ("COHERE_MODEL", "DIARIZATION_MODEL", "MOSS_MODEL"):
        monkeypatch.delenv(f"SEGMENTWRIGHT_{key}", raising=False)
    for name in models.SOURCES:
        monkeypatch.setitem(models.FILES, name, {"weight": (len(PAYLOAD), DIGEST)})
    files = {model: dict.fromkeys(names, DIGEST) for model, names in text.FILES.items()}
    monkeypatch.setattr(text, "FILES", files)
    calls = []

    def receive(url, stream, label, size):
        assert model_source.model_source() == "modelscope"
        assert url.startswith("https://modelscope.cn/")
        calls.append((label, size))
        stream.write(PAYLOAD)
        return DIGEST

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected Hugging Face download")

    monkeypatch.setattr(model_source, "_receive", receive)
    monkeypatch.setattr("huggingface_hub.snapshot_download", unexpected)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", unexpected)
    return calls


def test_external_ms_uses_existing_snapshot_files_without_writing_to_hub(downloads, tmp_path):
    snapshot = models._snapshot("nemotron")
    snapshot.mkdir(parents=True)
    (snapshot / "weight").write_bytes(PAYLOAD)
    models.FILES["nemotron"]["extra"] = (len(PAYLOAD), DIGEST)
    vad = tmp_path / "vad"
    args = ["install", "--external", "--firered-vad-model-dir", str(vad)]
    assert models.cli([*args, "--model-source", "modelscope"]) == 0
    assert model_source.model_source() == "huggingface"
    assert models.cli(args) == 0
    assert models.cli(["verify", *args[1:]]) == 0
    expected = []
    for name, source in models.SOURCES.items():
        repo, revision = model_source.ms_repository(*source)
        filename = {"vad": "VAD/weight", "nemotron": "extra"}.get(name, "weight")
        expected.append((f"{repo}@{revision}/{filename}", len(PAYLOAD)))
    assert sorted(downloads) == sorted(expected)
    assert [p for p in (tmp_path / "hub").rglob("*") if p.is_file()] == [snapshot / "weight"]
    for name, path in models.external_paths(vad).items():
        assert path == (vad if name == "vad" else models.cache_path(name, models._hashes(name)))


def test_standalone_cohere_respects_override_and_rejects_corruption(
    downloads, monkeypatch, tmp_path
):
    custom = tmp_path / "custom"
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_MODEL", str(custom))
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "modelscope")
    shared = models.install_cohere()
    assert shared == models.shared_cohere()
    assert (custom / "weight").read_bytes() == PAYLOAD
    assert len(downloads) == 1
    assert not (tmp_path / "hub").exists()
    (custom / "weight").write_bytes(b"no")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        models.install_cohere()
    assert (custom / "weight").read_bytes() == b"no"
    assert (shared / "weight").read_bytes() == PAYLOAD
    assert len(downloads) == 1


def test_modelscope_vad_failure_leaves_no_incomplete_directory(downloads, tmp_path):
    vad = tmp_path / "vad"
    args = ["install", "--external", "--model-source", "modelscope"]
    args += ["--firered-vad-model-dir", str(vad)]
    models.FILES["vad"]["extra"] = (len(PAYLOAD), hashlib.sha256(b"no").hexdigest())
    assert models.cli(args) == 1
    assert not vad.exists()
    assert not (tmp_path / "hub").exists()
    assert model_source.model_source() == "huggingface"


def test_modelscope_refuses_corrupt_snapshot_without_replacing_it(downloads):
    snapshot = models._snapshot("cohere")
    snapshot.mkdir(parents=True)
    (snapshot / "weight").write_bytes(b"no")
    assert models.cli(["install", "--external", "--model-source", "modelscope"]) == 1
    assert (snapshot / "weight").read_bytes() == b"no"
    assert models.shared_cohere() is None
    assert not downloads


def test_modelscope_classic_external_rejected_before_downloads(downloads, monkeypatch, capsys):
    monkeypatch.setattr(models, "_install_github", lambda path: pytest.fail("unexpected gh"))
    args = ["install", models.MODEL, "--external", "--github", "--model-source", "modelscope"]
    with pytest.raises(SystemExit) as exc:
        models.cli(args)
    assert exc.value.code == 2
    assert "kanaria" in capsys.readouterr().err
    assert not downloads


def test_modelscope_text_packs_use_common_layout_and_verify_offline(downloads, monkeypatch):
    root = text.model_root()
    args = ["test", "--model-source", "modelscope", "--language", "en"]
    monkeypatch.setattr(sys, "argv", args)
    text.main()
    pack = text.PACKS["en"]
    expected = []
    for model, names in text.FILES.items():
        repo, revision = model_source.ms_repository(model, text.REVISIONS[model])
        for name in names:
            if "/" in name and not name.startswith(pack + "/"):
                assert not (root / model / name).exists()
                continue
            assert (root / model / name).read_bytes() == PAYLOAD
            expected.append((f"{repo}@{revision}/{name}", None))
    assert sorted(downloads) == sorted(expected)
    downloads.clear()
    assert model_source.model_source() == "huggingface"
    text.install(root, languages=("en",))
    text.verify(root, text.UDMONO, pack=pack)
    monkeypatch.setenv("SEGMENTWRIGHT_MODEL_SOURCE", "invalid")
    monkeypatch.setattr(sys, "argv", ["test", "--verify", "--language", "en"])
    text.main()
    monkeypatch.setattr(sys, "argv", args)
    file = root / text.HORIZON / "config.json"
    file.write_bytes(b"no")
    with pytest.raises(ValueError, match="checksum mismatch"):
        text.main()
    assert not downloads
    assert file.read_bytes() == b"no"


def test_modelscope_checks_available_space_at_shared_destination(downloads, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    checked = []
    disk_usage = catalog.shutil.disk_usage

    def check(path):
        checked.append(path)
        return disk_usage(path)

    monkeypatch.setattr(catalog.shutil, "disk_usage", check)
    with model_source.using_model_source("modelscope"):
        catalog.check_space(("ja",), None)
        first = catalog.missing_bytes(("ja",))
        snapshot = models._snapshot("moss")
        snapshot.mkdir(parents=True)
        (snapshot / "weight").write_bytes(PAYLOAD)
        assert catalog.missing_bytes(("ja",)) == first - len(PAYLOAD)
        monkeypatch.setenv("SEGMENTWRIGHT_MOSS_MODEL", str(tmp_path / "custom"))
        assert catalog.missing_bytes(("ja",)) == first
    assert checked == [shared]
    assert not downloads
