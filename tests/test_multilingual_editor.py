"""Offline contracts for multilingual transcripts and dense speech."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from segmentwright.aligners.cohere_mapping import cohere_bounds
from segmentwright.languages import LANGUAGES
from segmentwright.resegmentation.import_repair import editor_text
from segmentwright.resegmentation.ja_runtime import display_rows
from segmentwright.scribe.cohere.recovery import Transcript
from segmentwright.speech_syntax import LAYOUTS, audio_worker, relisten, runtime, text_horizon
from segmentwright.speech_syntax._solver.capacity import (
    DisplayCapacityError,
    ReadingTimeShortfall,
    tail_schedule,
)
from segmentwright.speech_syntax._solver.unicode import View


@pytest.mark.parametrize(
    ("language", "parts", "expected"),
    [
        ("ja", ["山の", "風"], "山の風"),
        ("zh", ["读 A", "和 2。"], "读 A和 2。"),
        ("ko", ["파란", "하늘"], "파란 하늘"),
        ("en", ["Blue", "sky"], "Blue sky"),
        ("de", ["Blauer", "Himmel"], "Blauer Himmel"),
        ("fr", ["Bonjour\u202f!", "Alors ?"], "Bonjour\u202f! Alors ?"),
        ("es", ["¿Cómo", "va?"], "¿Cómo va?"),
        ("it", ["L’alba", "chiara"], "L’alba chiara"),
        ("pt", ["Céu", "azul"], "Céu azul"),
        ("nl", ["Blauwe", "lucht"], "Blauwe lucht"),
    ],
)
def test_relisten_and_import_join_identically(language, parts, expected):
    batch = {"audio_chunk_index": [(0, 0), (0, 1)], "attention_mask": object()}
    request = SimpleNamespace(to=lambda *a, **kw: batch)
    processor = SimpleNamespace(
        apply_transcription_request=lambda *a, **kw: request,
        decode=lambda *a, **kw: parts,
        align_word_timestamps=lambda *a, **kw: [
            {"alignment_error": None, "unaligned_words": []} for _ in parts
        ],
    )
    model = SimpleNamespace(
        device="cpu",
        dtype=None,
        generation_config=SimpleNamespace(eos_token_id=9),
        generate=lambda **kw: SimpleNamespace(
            sequences=SimpleNamespace(tolist=lambda: [[9], [9]]), alignment_logits=None
        ),
    )
    worker = SimpleNamespace(
        torch=SimpleNamespace(inference_mode=nullcontext), Transcript=Transcript
    )
    rows = relisten._decode(worker, processor, model, [object()], language, False)
    assert rows == [Transcript(expected, True)]
    assert editor_text(parts, language) == expected
    duration = max(500, len(expected) * LANGUAGES[language].ms_per_character)
    pred = runtime.prediction(
        dict(text=expected, duration_ms=duration),
        language,
        dict(t=[[0, len(expected), 0, duration, 0]], turn=[], split=[]),
    )
    assert display_rows(pred, expected, mode="speech-syntax", language=language) == [
        (expected, 0, duration)
    ]


@pytest.mark.parametrize(
    ("language", "text", "timed", "spans"),
    [
        ("ko", "가나 말", ["가나", "말"], [(0, 4), (5, 8)]),
        ("fr", "l’e\u0301te\u0301\xa0bleu", ["l’été", "bleu"], [(0, 7), (8, 12)]),
    ],
)
def test_spaced_alignment_includes_whole_decomposed_graphemes(language, text, timed, spans):
    tokens = pytest.importorskip("tokenizers")

    def targets(source, lang):
        assert (source, lang) == (text, language)
        return ([(word, [1]) for word in timed],)

    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(
            backend_tokenizer=SimpleNamespace(normalizer=tokens.normalizers.NFKC()),
            convert_tokens_to_string=lambda parts: parts[0].removeprefix("▁"),
        ),
        word_start_token="▁",
        _alignment_targets=targets,
    )
    words = [(t, 0, 1) for t in timed]
    assert cohere_bounds(processor, text, language, words, spaced=True) == spans


def test_expanded_characters_have_one_source_time_interval(monkeypatch):
    def timestamps(*args):
        return [
            ((0, 1), ("株", 0.0, 0.1)),
            ((0, 1), ("式", 0.1, 0.2)),
            ((0, 1), ("会", 0.2, 0.3)),
            ((0, 1), ("社", 0.3, 0.4)),
            ((1, 2), ("月", 0.6, 0.9)),
        ]

    monkeypatch.setattr(audio_worker, "_timestamps", timestamps)
    assert audio_worker._align(
        None, None, [], {"pcm": "a", "ms": 1000}, {"text": "㍿月"}, "ja"
    ) == [[0, 1, 0, 400, "株式会社"], [1, 2, 600, 900, "月"]]


def test_boundaries_respect_nonbreaking_spaces_and_graphemes():
    assert text_horizon.boundaries("Deux\xa0mots ici") == {9}
    assert text_horizon.boundaries("Oui\u202f! Encore") == {5}
    assert text_horizon.boundaries("3\u202f000 euros") == {5}
    with pytest.raises(ValueError, match="range"):
        runtime.prediction(
            dict(text="a\u0301bc", duration_ms=1000),
            "fr",
            dict(t=[[0, 4, 0, 1000, 1]], turn=[], split=[]),
        )


@pytest.mark.parametrize("stop", [" !", " ?", " :", " ;", "  !", " ?!", "\xa0:", "\u202f?"])
def test_spaced_punctuation_stays_with_the_preceding_speech(stop):
    left = "Oui" + stop
    source = left + " Encore"
    assert text_horizon.boundaries(source) == {len(left)}
    assert View(source).at(3) == len(left)


@pytest.mark.parametrize("right", [" ¿Cómo?", " ¡Hola!", " - Hello"])
def test_opening_marks_stay_with_the_following_speech(right):
    assert text_horizon.boundaries("A." + right) == {2}


@pytest.mark.parametrize("text", ["day- and nightwear", "Yes… — no", "One … two", "A - B"])
def test_punctuation_queries_use_the_same_gap_as_the_editor(text):
    from segmentwright.speech_syntax._solver.unicode import View

    sites = text_horizon._view(text)[2]
    assert set(sites.values()) <= set(View(text).slots.values())


def test_suspended_compound_keeps_its_hyphen():
    text = "day- and nightwear"
    assert text_horizon.boundaries(text) == {4, 8}
    assert 4 in text_horizon._view(text)[2].values()


def test_reading_relaxation_uses_largest_feasible_rate_with_mandatory_cues():
    # The first short reply needs 500 ms, leaving 610 for the other ten characters.
    screens = [(0, 1), (1, 11), (1, 6), (6, 11)]
    with pytest.raises(ReadingTimeShortfall) as exc:
        tail_schedule(1110, 11, screens, 83)
    assert exc.value.ms_per_char == 61
    assert tail_schedule(1110, 11, screens, 61)[0] == 0
    assert tail_schedule(1110, 11, [*screens, (0, 11)], 83)[0] == 197
    with pytest.raises(DisplayCapacityError, match="minimum cue duration"):
        tail_schedule(999, 11, screens, 83)


def test_validation_needs_an_explicit_chunk_budget_for_fast_speech(monkeypatch):
    monkeypatch.setitem(LAYOUTS, "ko", (16, 83))
    source = "초록 새싹이 보인다"
    n = len(source)
    duration = n * 79
    req = dict(text=source, duration_ms=duration)
    data = dict(t=[[0, n, 0, duration, 0]], turn=[], split=[])
    with pytest.raises(ValueError, match="timing"):
        runtime.prediction(req, "ko", data)
    pred = runtime.prediction(req, "ko", dict(data, ms_per_character=79))
    assert pred["reading_time_relaxation"] == {
        "standard_ms_per_character": 83,
        "applied_ms_per_character": 79,
    }
    assert display_rows(pred, source, mode="speech-syntax", language="ko") == [
        (source, 0, duration)
    ]
    pred["reading_time_relaxation"]["applied_ms_per_character"] = 80
    with pytest.raises(ValueError, match="cue"):
        display_rows(pred, source, mode="speech-syntax", language="ko")
    with pytest.raises(ValueError, match="reading time"):
        runtime.prediction(req, "ko", dict(data, ms_per_character=0))
