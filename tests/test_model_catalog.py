"""Exercise public model management offline with synthetic file pins."""

import hashlib

import pytest

from segmentwright import models
from segmentwright.models import catalog
from segmentwright.speech_syntax import text_models as text


def test_sizes_cover_exactly_the_pinned_text_files():
    files = {repo: set(names) for repo, names in catalog._SHARED.items()}
    assert set(catalog._PACKS) == set(text.PACKS.values())
    for pack, names in catalog._PACKS.items():
        files[text.UDMONO].update(f"{pack}/{name}" for name in names)
    assert files == {repo: set(names) for repo, names in text.FILES.items()}


@pytest.fixture
def audio(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("SEGMENTWRIGHT_SHARED_MODEL_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SEGMENTWRIGHT_SPEECH_TEXT_MODELS", str(tmp_path / "text"))
    monkeypatch.setenv("SEGMENTWRIGHT_JA_MODEL_DIR", str(tmp_path / "absent"))
    for var in ("COHERE_MODEL", "DIARIZATION_MODEL", "MOSS_MODEL"):
        monkeypatch.delenv(f"SEGMENTWRIGHT_{var}", raising=False)
    monkeypatch.setattr(models.sys, "prefix", str(tmp_path / "venv"))
    paths = models.external_paths()
    for key, directory in paths.items():
        monkeypatch.setitem(models.FILES, key, {"weight": (2, hashlib.sha256(b"ok").hexdigest())})
        directory.mkdir(parents=True)
        (directory / "weight").write_bytes(b"ok")
    return paths


@pytest.fixture
def packs(audio, monkeypatch):
    digest = hashlib.sha256(b"ok").hexdigest()
    files = {repo: dict.fromkeys(names, digest) for repo, names in text.FILES.items()}
    monkeypatch.setattr(text, "FILES", files)
    for repo, names in files.items():
        for name in names:
            if "/" in name and not name.startswith(("en_ewt/", "it_parlamint/")):
                continue
            path = text.model_root() / repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ok")
    return text.model_root() / text.UDMONO


def test_list_all_or_selected_with_locations_and_sizes(audio, capsys):
    assert models.cli(["list"]) == 0
    out = capsys.readouterr().out
    assert models.MODEL not in out
    assert "Missing" in out and "Present" in out and "MiB" in out
    for name, path in audio.items():
        assert str(path) in out and models.SOURCES[name][1] in out
    assert all(revision in out for revision in text.REVISIONS.values())
    assert all(pack in out for pack in text.PACKS.values())
    assert models.cli(["status", "--language", "es", "--language", "ko"]) == 0
    out = capsys.readouterr().out
    assert "es_ancora" in out and "ko_kaist" in out and "ja_gsd" not in out


def test_estimate_counts_missing_files_once(audio):
    shared = sum(sum(sizes.values()) for sizes in catalog._SHARED.values())
    english = sum(catalog._PACKS["en_ewt"].values())
    assert catalog.missing_bytes(("en", "en")) == shared + english
    (audio["vad"] / "weight").unlink()
    assert catalog.missing_bytes(("en",)) == shared + english + 2
    path = text.model_root() / text.HORIZON / "NOTICE"
    path.parent.mkdir(parents=True)
    path.write_bytes(bytes(catalog._SHARED[text.HORIZON]["NOTICE"]))
    assert catalog.missing_bytes(("en",)) == shared + english + 2 - path.stat().st_size


def test_space_check_accounts_for_shared_models_and_selected_packs(audio, monkeypatch):
    from types import SimpleNamespace

    exact = catalog.missing_bytes(("ja",))
    monkeypatch.setattr(catalog.shutil, "disk_usage", lambda path: SimpleNamespace(free=exact))
    catalog.check_space(("ja", "ja"), None)
    with pytest.raises(RuntimeError, match="Insufficient space"):
        catalog.check_space(("ja", "en"), None)


def test_verify_installed_and_explicit_packs(packs, capsys):
    assert models.cli(["verify"]) == 0
    assert "en, it" in capsys.readouterr().out
    assert models.cli(["verify", "--language", "it", "--language", "en"]) == 0
    assert models.cli(["verify", "--language", "ja"]) == 1
    assert "ja_gsd" in capsys.readouterr().err
    assert models.cli(["verify", "--all"]) == 1
    path = packs / "it_parlamint" / "meta.json"
    path.write_bytes(b"no")
    assert models.cli(["verify"]) == 1
    assert "checksum mismatch" in capsys.readouterr().err
    path.unlink()
    assert models.cli(["verify"]) == 1
    assert models.cli(["verify", "--language", "en"]) == 0


def test_verify_needs_at_least_one_pack_and_checks_shared_files(audio, capsys):
    assert models.cli(["verify"]) == 1
    assert "segmentwright setup" in capsys.readouterr().err
    (audio["cohere"] / "weight").write_bytes(b"no")
    assert models.cli(["verify", "--language", "en"]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_external_commands_isolate_audio_and_respect_existing_overrides(
    audio, tmp_path, monkeypatch
):
    from segmentwright.scribe.kanaria import runtime as kanaria

    monkeypatch.setattr(kanaria, "root", lambda: pytest.fail("unexpected Kanaria lookup"))
    monkeypatch.setattr(kanaria, "load_installation", lambda: pytest.fail("unexpected Kanaria"))
    assert models.cli(["install", "--external"]) == 0
    assert models.cli(["verify", "--external"]) == 0
    custom = tmp_path / "override"
    custom.mkdir()
    (custom / "weight").write_bytes(b"no")
    monkeypatch.setenv("SEGMENTWRIGHT_COHERE_MODEL", str(custom))
    assert models.cli(["install", "--external"]) == 1
    assert (custom / "weight").read_bytes() == b"no"


def test_external_download_only_missing_snapshot_files(audio, monkeypatch):
    import huggingface_hub

    snapshot = audio["nemotron"]
    monkeypatch.setitem(models.FILES["nemotron"], "extra", (2, hashlib.sha256(b"ok").hexdigest()))
    calls = []

    def download(*, repo_id, revision, allow_patterns):
        assert (repo_id, revision) == models.SOURCES["nemotron"]
        calls.append(allow_patterns)
        (snapshot / "extra").write_bytes(b"ok")
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    models.install_external()
    models.install_external()
    assert calls == [["extra"]]
    assert (models.verify_external()["nemotron"] / "extra").read_bytes() == b"ok"


def test_legacy_explicit_external_includes_kanaria(audio, monkeypatch):
    from segmentwright.scribe.kanaria import runtime as kanaria

    calls = []
    monkeypatch.setattr(models, "require_model", lambda path: calls.append("classic"))
    monkeypatch.setattr(kanaria, "load_installation", lambda: calls.append("kanaria"))
    assert models.cli(["verify", models.MODEL, "--external"]) == 0
    assert calls == ["classic", "kanaria"]


@pytest.mark.parametrize(
    "options",
    [["--language", "en", "--all"], ["--external", "--all"], [models.MODEL, "--language", "en"]],
)
def test_conflicting_verification_modes(options):
    with pytest.raises(SystemExit) as error:
        models.cli(["verify", *options])
    assert error.value.code == 2
