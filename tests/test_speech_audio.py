"""Synthetic tests for speech alignment and isolated audio workers."""

import hashlib
import os
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from segmentwright.speech_syntax import audio
from segmentwright.speech_syntax import audio_worker as worker


def test_audio_runtime_checks_only_shared_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.sys, "prefix", str(tmp_path))
    monkeypatch.setenv("SEGMENTWRIGHT_JA_COHERE_LIB", str(tmp_path / "cohere"))
    for module in ("cohere_asr_v2", "nemotron3_diarization"):
        (tmp_path / "cohere/transformers/models" / module).mkdir(parents=True)
    with pytest.raises(ValueError, match="MOSS"):
        audio.runtime_paths()
    moss = tmp_path / "alignment-runtimes/moss/lib"
    (moss / "transformers").mkdir(parents=True)
    monkeypatch.setattr(audio, "verify_external", lambda path: {"vad": path})
    paths = audio.runtime_paths(tmp_path / "vad")
    assert paths == {"vad": tmp_path / "vad", "cohere_lib": tmp_path / "cohere", "moss_lib": moss}


@pytest.mark.parametrize(("device", "batch_size"), [("cuda", None), ("cpu", 1)])
def test_audio_worker_isolation_and_failure(tmp_path, monkeypatch, device, batch_size):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("HF_TOKEN", "dummy")
    paths = {k: tmp_path / k for k in ("cohere_lib", "moss_lib", "cohere", "moss", "nemotron")}
    calls = []

    def launch(cmd, *, env, **kwargs):
        model, directory, root, lang, actual_device, cap = cmd[-6:]
        assert (directory, root, lang) == (paths[model], tmp_path, "ja")
        assert (actual_device, cap) == (device, "" if batch_size is None else str(batch_size))
        assert env["CUDA_VISIBLE_DEVICES"] == ("" if device == "cpu" else "3")
        assert "GEMINI_API_KEY" not in env and "HF_TOKEN" not in env
        assert env["HF_HUB_OFFLINE"] == "1"
        overlay = "moss_lib" if model == "moss" else "cohere_lib"
        assert Path(env["PYTHONPATH"].split(os.pathsep)[0]) == paths[overlay]
        assert Path(env["HF_MODULES_CACHE"]).is_relative_to(tmp_path)
        calls.append(model)
        return SimpleNamespace(returncode=1 if model == "moss" else 0)

    monkeypatch.setattr(audio.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="moss .*audio.log"):
        audio.prepare(tmp_path, "ja", paths=paths, device=device, batch_size=batch_size)
    assert calls == ["cohere", "nemotron", "moss"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_stale_pcm_is_rejected(tmp_path):
    wav = tmp_path / "voice.wav"
    pcm = bytes(32)
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16_000, 0, "NONE", "NONE"))
        f.writeframes(pcm)
    part = {"ms": 1, "pcm": hashlib.sha256(pcm).hexdigest()}
    assert worker._pcm(wav, part).shape == (16,)
    with pytest.raises(ValueError, match="duration"):
        worker._pcm(wav, dict(part, ms=2))
    with pytest.raises(ValueError, match="checksum"):
        worker._pcm(wav, dict(part, pcm="changed"))


def test_whole_transcript_remains_intact_across_long_audio():
    part = {"pcm": "x", "ms": 73_000, "cuts": [[0, 30_000], [30_000, 73_000]]}
    preset = {"text": "A new kite.", "texts": ["A new kite."]}
    assert list(worker._slices(part, preset)) == [(0, 73_000, 0, preset["text"])]
    with pytest.raises(ValueError, match="different audio"):
        list(worker._slices(part, dict(preset, pcm="y")))


@pytest.mark.parametrize(("language", "unit", "gap"), [("en", "Tea", "  "), ("ja", "お茶", "")])
def test_spans_keep_original_text_and_part_clock(monkeypatch, language, unit, gap):
    part = {"pcm": "x", "ms": 3000}
    preset = {
        "text": unit + gap + unit,
        "texts": [unit, "", unit],
        "cuts": [[0, 1000], [1000, 2000], [2000, 3000]],
    }
    samples = np.zeros(48_000)

    def observe(model, processor, audio_slice, text, lang):
        assert (len(audio_slice), text, lang) == (16_000, unit, language)
        return [((0, len(unit)), (unit, 0.25, 0.75))]

    monkeypatch.setattr(worker, "_timestamps", observe)
    assert worker._align(None, None, samples, part, preset, language) == [
        [0, len(unit), 250, 750, unit],
        [len(unit + gap), len(preset["text"]), 2250, 2750, unit],
    ]
    with pytest.raises(ValueError, match="original text"):
        list(worker._slices(part, dict(preset, text=unit + "!" + unit)))


def test_missing_timestamps_for_punctuation_only(monkeypatch):
    monkeypatch.setattr(worker, "_timestamps", lambda *args: [])
    part = {"pcm": "placeholder", "ms": 1000}
    with pytest.raises(ValueError, match="No timestamps for transcript"):
        worker._align(None, None, np.zeros(16_000), part, {"text": "…"}, "zh")


def test_english_offsets_before_normalization():
    tokens = pytest.importorskip("tokenizers")
    tokenizer = SimpleNamespace(
        backend_tokenizer=SimpleNamespace(normalizer=tokens.normalizers.NFKC()),
        convert_tokens_to_string=lambda parts: parts[0].removeprefix("▁"),
    )
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        word_start_token="▁",
        _alignment_targets=lambda text, lang: ([("fish", [1]), ("!", []), ("go", [2])],),
    )
    text = "ﬁsh ! ｇo"
    words = [("fish", 0, 1), ("go", 2, 3)]
    assert worker.cohere_bounds(processor, text, "en", words, spaced=True) == [(0, 3), (6, 8)]
    with pytest.raises(ValueError, match="word mismatch"):
        worker.cohere_bounds(processor, text, "en", words[::-1], spaced=True)


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_long_speaker_inference_carries_cache_and_discards_lookahead(monkeypatch, device):
    monkeypatch.setattr(worker, "DEFAULT_MAX_CHUNK_SEC", 0)

    class Processor:
        num_samples_first_audio_chunk = num_samples_per_audio_chunk = 5
        num_mel_frames_per_step = 3

        @staticmethod
        def audio_chunk_start(frame):
            return frame

        def __call__(self, block, **flags):
            assert flags["is_streaming"]
            assert flags["is_first_audio_chunk"] == (block[0] == 0)
            size = len(block) if flags["is_last_audio_chunk"] else self.num_mel_frames_per_step
            return SimpleNamespace(to=lambda target: {"block": block[:size], "target": target})

    def score(block, speaker_cache, target):
        assert target == device
        assert speaker_cache == (block[0] or None)
        return SimpleNamespace(logits=block, speaker_cache=block[-1] + 1)

    source = np.arange(10)
    result = np.concatenate(list(worker._speaker_frames(score, Processor(), source, device)))
    np.testing.assert_array_equal(result, source)
