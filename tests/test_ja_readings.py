"""Japanese editor regressions without an installed dictionary or model weights."""

from types import SimpleNamespace

import pytest

from segmentwright.resegmentation import ja_runtime
from segmentwright.resegmentation.integrated import correspondence as corr


class Tagger:
    def __call__(self, text):
        readings = {"何": "ナン", "今日": "キョウ", "あの": "アノ", "がん": "ガン"}
        yield SimpleNamespace(
            surface=text,
            is_unk=text not in readings,
            feature=SimpleNamespace(kana=readings.get(text)),
        )

    def nbest(self, word, n):
        assert (word, n) == ("何", 4)
        return "何\tナン\tナン\nEOS\n何\tナニ\tナニ\nEOS\n何\tナニ\tナニ\nEOS\n"


@pytest.fixture
def dictionary(monkeypatch):
    monkeypatch.setattr(corr, "tagger", Tagger)
    corr.normalize.cache_clear()
    corr._readings.cache_clear()
    yield
    corr.normalize.cache_clear()
    corr._readings.cache_clear()


def test_kana_and_unknown_words_keep_original_offsets(dictionary):
    assert corr.normalize("？ｶﾞ ん", True) == [("が", 1, 3), ("ん", 4, 5)]
    assert corr.normalize("未知", True) == [("未", 0, 1), ("知", 1, 2)]
    assert corr.normalize(" 今日", True) == [(u, 1, 3) for u in "きょう"]


def test_recover_only_the_missing_word_with_one_unique_reading(dictionary):
    text = "あのなにだろう"
    parts = ["あの", "何", "だろう"]
    base = corr._project(text, parts, True)
    result = corr.project(text, parts, True)
    assert not base[1]["edge"]
    assert result[1] == dict(lhs=2, h=4, edge=True, cov=1, ctx=7, rd=True)
    assert result[0] == base[0] and result[2] == base[2]
    assert parts[1] == "何"


@pytest.mark.parametrize("text", ["なになに", "なになん", "なん"])
def test_repeated_ambiguous_or_already_matched_reading_is_not_retried(dictionary, text):
    assert corr.project(text, ["何"], True) == corr._project(text, ["何"], True)


@pytest.mark.parametrize(
    ("start", "end", "bad", "keep"),
    [
        (-750, 0, ["coverage"], False),
        (1000, 1700, ["partial"], False),
        (999, 1700, ["partial"], True),
        (-750, 1, ["coverage"], True),
        (1000, 1700, ["short"], True),
    ],
)
def test_only_weak_out_of_chunk_matches_are_excluded(monkeypatch, start, end, bad, keep):
    data = {"k": dict(off=1000, samples=16000, mapped=[])}
    win = dict(start_sample=0, end_sample=48000, segments=[{}])
    best = dict(k="k", uid="k.0.2", a=0, b=2, new=[100, 500], margin=100, bad=[])
    other = dict(best, new=[start, end], margin=200, bad=bad.copy())
    monkeypatch.setattr(corr, "one", lambda *_: [best, other])
    corr.map_windows(data, [win])
    assert data["k"]["mapped"] == [other if keep else best]
    assert ("windows" in data["k"]["mapped"][0]["bad"]) == keep
    assert not best["bad"]


def test_reading_dependencies_belong_to_audio_runtime(monkeypatch, tmp_path):
    from segmentwright.scribe.kanaria import runtime

    monkeypatch.setattr(ja_runtime.sys, "prefix", str(tmp_path))
    monkeypatch.delenv("SEGMENTWRIGHT_JA_COHERE_LIB", raising=False)
    monkeypatch.setenv("SEGMENTWRIGHT_GINZA_PYTHON", ja_runtime.sys.executable)
    monkeypatch.setattr(ja_runtime, "require_model", lambda path: path)
    monkeypatch.setattr(ja_runtime, "verify_external", lambda _: {})
    monkeypatch.setattr(runtime, "load_installation", lambda: tmp_path)
    config = SimpleNamespace(integrated_model_dir=tmp_path, firered_vad_model_dir=tmp_path)
    root = tmp_path / "alignment-runtimes"
    audio = root / "cohere/lib"
    (audio / "transformers/models/nemotron3_diarization").mkdir(parents=True)
    (audio / "fugashi").mkdir()
    (root / "moss/lib/transformers").mkdir(parents=True)
    with pytest.raises(ValueError, match="requirements-ja-audio"):
        ja_runtime.runtime_paths(config)
    dic = audio / "unidic_lite/dicdir/sys.dic"
    dic.parent.mkdir(parents=True)
    dic.touch()
    assert ja_runtime.runtime_paths(config)["moss_lib"] == str(root / "moss/lib")
