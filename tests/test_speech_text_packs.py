"""Offline language pack and contraction tests with synthetic inputs."""

import hashlib
import sys
from types import SimpleNamespace

import pytest

from segmentwright.languages import LANGUAGES
from segmentwright.speech_syntax import text, text_models, text_ud


def test_pack_manifest_covers_exactly_the_selected_languages(monkeypatch):
    pins = text_models.FILES[text_models.UDMONO]
    packs = {name.partition("/")[0] for name in pins if "/" in name}
    assert packs == {profile.pack for profile in LANGUAGES.values()}
    assert set(text_models._OPTIONAL_LEXICONS) <= packs
    for pack in packs:
        assert {name.partition("/")[2] for name in pins if name.startswith(pack + "/")} == {
            "meta.json",
            "parser.safetensors",
            "parser_config.json",
            "seg.safetensors",
            "seg_config.json",
            "vocabs.json",
        }
    monkeypatch.setattr(text, "_worker", lambda script, request, device: request)
    for code, profile in LANGUAGES.items():
        assert text.dependencies({}, {}, code)["pack"] == profile.pack


def test_shared_files_are_checked_once_and_verification_is_offline(monkeypatch, tmp_path):
    downloaded = []
    checked = []
    verify = text_models._verify

    def download(*, repo_id, filename, revision, local_dir):
        assert revision == text_models.REVISIONS[repo_id]
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
        downloaded.append(path)

    def check(path, expected):
        checked.append(path)
        verify(path, expected)

    digest = hashlib.sha256(b"test").hexdigest()
    files = {model: dict.fromkeys(names, digest) for model, names in text_models.FILES.items()}
    monkeypatch.setattr(text_models, "FILES", files)
    monkeypatch.setattr(text_models, "_verify", check)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setenv("SEGMENTWRIGHT_SPEECH_TEXT_MODELS", str(tmp_path))
    args = ["test", "--language", "fr", "--language", "ko", "--language", "fr"]
    monkeypatch.setattr(sys, "argv", [*args, "--verify"])
    with pytest.raises(FileNotFoundError):
        text_models.main()
    assert not downloaded
    checked.clear()
    monkeypatch.setattr(sys, "argv", args)
    text_models.main()
    chosen = {LANGUAGES[code].pack for code in ("fr", "ko")}
    expected = {
        tmp_path / model / name
        for model, names in files.items()
        for name in names
        if "/" not in name or name.partition("/")[0] in chosen
    }
    assert set(downloaded) == expected and downloaded == checked
    assert len(checked) == len(expected)
    monkeypatch.setattr(sys, "argv", [*args, "--verify"])
    checked.clear()
    text_models.main()
    assert downloaded == checked
    with pytest.raises(FileNotFoundError, match="--language ja"):
        text_models.verify(tmp_path, text_models.UDMONO, pack=LANGUAGES["ja"].pack)
    with pytest.raises(ValueError, match="Unknown UDMono pack"):
        text_models.verify(tmp_path, text_models.UDMONO, pack="unknown")
    with pytest.raises(ValueError, match="supported"):
        text_models.install(tmp_path, languages=("de", "unknown"))
    monkeypatch.setattr(sys, "argv", ["test", "--all"])
    text_models.main()
    assert len(downloaded) == sum(map(len, files.values()))


def test_old_lexicon_is_optional_and_verified_if_present(monkeypatch, tmp_path):
    pack = LANGUAGES["en"].pack
    path = tmp_path / text_models.UDMONO / pack
    path.mkdir(parents=True)
    (path / "meta.json").write_bytes(b"test")
    digest = hashlib.sha256(b"test").hexdigest()
    monkeypatch.setattr(
        text_models,
        "FILES",
        {text_models.UDMONO: {f"{pack}/meta.json": digest}, text_models.ENCODER: {}},
    )
    text_models.verify(tmp_path, text_models.UDMONO, pack=pack)
    lexicon = path / "lemma_lexicon.json"
    lexicon.write_bytes(b"test")
    with pytest.raises(ValueError, match="checksum"):
        text_models.verify(tmp_path, text_models.UDMONO, pack=pack)
    monkeypatch.setattr(text_models, "_OPTIONAL_LEXICONS", {pack: digest})
    text_models.verify(tmp_path, text_models.UDMONO, pack=pack)


@pytest.mark.parametrize(
    ("surface", "forms"),
    [("du", ("de", "le")), ("al", ("a", "el")), ("zum", ("zu", "dem")), ("do", ("de", "o"))],
)
def test_expanded_contractions_use_shared_original_offsets(surface, forms):
    words = [
        SimpleNamespace(form=forms[0], head=3, deprel="case", upos="ADP"),
        SimpleNamespace(form=forms[1], head=3, deprel="det", upos="DET"),
        SimpleNamespace(form="x", head=0, deprel="root", upos="NOUN"),
    ]
    tokens = [
        SimpleNamespace(is_mwt=True, words=words[:2]),
        SimpleNamespace(is_mwt=False, words=words[2:]),
    ]
    doc = [SimpleNamespace(words=words, tokens=tokens)]
    raw = surface + " x"
    end = len(surface)
    output = []
    text_ud._append_turn(output, raw, 3, doc, [[(0, end), (end + 1, end + 2)]])
    assert [row[:3] for row in output] == [
        [3, end + 3, 2],
        [3, end + 3, 2],
        [end + 4, end + 5, -1],
    ]
    with pytest.raises(ValueError, match="overlap"):
        text_ud._append_turn([], raw, 3, doc, [[(0, end), (end - 1, end + 2)]])
