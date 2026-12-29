from dataclasses import replace

import pytest

from segmentwright.scribe.cache import TranscriptCache, TranscriptCacheKey
from segmentwright.scribe.presets import PRESETS
from segmentwright.scribe.prompts import NO_SPEECH


def test_previous_model_cache_is_not_reused(tmp_path):
    cache = TranscriptCache(tmp_path)
    old = TranscriptCacheKey("source", 0.0, 1.0, "audiohash", "microsoft/mai-transcribe-1.5", "ja")
    new = replace(old, model="microsoft/mai-transcribe-2")
    cache.save(old, text="old transcript", metadata={})
    assert cache.load(new) is None
    cache.save(new, text="new transcript", metadata={})
    assert cache.load(old).text == "old transcript"
    assert cache.load(new).text == "new transcript"


@pytest.mark.parametrize(
    "raw",
    [
        {"text": ""},
        {"choices": [{"message": {"content": NO_SPEECH["en"]}}]},
        {"choices": [{"message": {"content": '{"lines":[]}'}}]},
        {"error": {"code": 400, "message": "HTTP 400: ASR_RESPONSE_HAVE_NO_WORDS"}},
    ],
)
def test_cached_silence_requires_evidence(tmp_path, raw):
    cache = TranscriptCache(tmp_path)
    model = PRESETS["qwen-audio-3.1-asr-flash"].model if "error" in raw else "example"
    key = TranscriptCacheKey("source", 0.0, 1.0, "audiohash", model, "en")
    cache.save(key, text="", metadata={"raw_response": raw})
    assert cache.load(key).text == ""
    cache.save(key, text="", metadata={"raw_response": {"text": "unexpected speech"}})
    assert cache.load(key) is None
