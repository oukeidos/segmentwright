"""Speech inference tests with synthetic PCM and local stand-ins for model runtimes."""

import hashlib
import io
import json
import sys
import wave
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from segmentwright.scribe.cohere import recovery
from segmentwright.speech_syntax import audio, audio_worker, relisten


@pytest.mark.parametrize("options", [{"device": "auto"}, {"batch_size": 0}, {"batch_size": True}])
def test_invalid_audio_options_rejected_before_loading(tmp_path, options):
    with pytest.raises(ValueError, match="device|batch size"):
        audio.prepare(tmp_path, "en", paths={}, **options)


@pytest.mark.parametrize("chunks", [1, 2])
def test_alignment_keeps_only_the_required_layers_in_chunk_order(monkeypatch, chunks):
    torch = pytest.importorskip("torch")
    module = "transformers.models.cohere_asr_v2.modeling_cohere_asr_v2"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(CohereAsrV2AlignmentLogits=dict))
    batch = SimpleNamespace(
        input_features=torch.arange(chunks).reshape(chunks, 1),
        attention_mask=torch.ones((chunks, 1)),
        audio_chunk_index=[(0, i) for i in range(chunks)],
    )

    class Encoder:
        device = "cpu"
        dtype = torch.float32

        def __call__(self, features, *, attention_mask, output_hidden_states):
            assert features.dtype == self.dtype and features.shape == (1, 1)
            assert attention_mask.shape == (1, 1)
            assert output_hidden_states == [3, 1]
            return features

    def align(text, scores, mask, *, audio_chunk_index, language):
        assert audio_chunk_index == batch.audio_chunk_index
        assert scores["word_timestamp_logits"].flatten().tolist() == list(range(chunks))
        assert scores["word_boundary_logits"].flatten().tolist() == list(range(1, chunks + 1))
        return {"unaligned_words": [], "chunks": [{"text": text, "timestamp": [0, 1]}]}

    config = SimpleNamespace(word_timestamp_layer=2, word_boundary_layer=0)
    model = SimpleNamespace(
        model=SimpleNamespace(encoder=Encoder()),
        config=SimpleNamespace(alignment_head_config=config),
        get_alignment_logits=lambda states, *_: SimpleNamespace(
            word_timestamp_logits=states, word_boundary_logits=states + 1
        ),
    )
    processor = SimpleNamespace(
        apply_transcription_request=lambda *a, **kw: batch,
        align_word_timestamps=align,
    )
    monkeypatch.setattr(audio_worker, "cohere_bounds", lambda *args: [(0, 1)])
    assert list(audio_worker._timestamps(model, processor, [], "月", "ja")) == [
        ((0, 1), ("月", 0, 1))
    ]


def _silence(path, seconds):
    pcm = bytes(seconds * 16_000 * 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "NONE"))
        wav.writeframes(pcm)
    return dict(language="en", ms=seconds * 1000, pcm=hashlib.sha256(pcm).hexdigest())


@pytest.mark.parametrize(
    ("device", "cap", "expected"),
    [("cpu", None, [1, 1, 1, 1]), ("cuda", 2, [2, 1, 1]), ("cuda", None, [3, 1])],
)
def test_moss_loads_once_and_resets_each_part(monkeypatch, tmp_path, device, cap, expected):
    # No CUDA API is present in the fake CPU runtime.
    torch = SimpleNamespace(
        float32="fp32",
        bfloat16="bf16",
        inference_mode=nullcontext,
        random=SimpleNamespace(default_generator=SimpleNamespace(manual_seed=lambda n: None)),
    )
    if device == "cuda":
        torch.cuda = SimpleNamespace(is_available=lambda: True)
        torch.manual_seed = torch.set_num_threads = lambda n: None
    loads, batches = [], []

    class Inputs(dict):
        __getattr__ = dict.__getitem__

        def to(self, target):
            assert target == device
            return self

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda ids, **opts: "[0.0][S0]test[0.1]")

        def apply_chat_template(self, *args, **opts):
            return "task"

        def __call__(self, text, audio, **opts):
            assert text == ["task"] * len(audio)
            shape = (len(audio), (len(audio[0]) + 1279) // 1280)
            return Inputs(
                input_ids=np.full(shape, 151671),
                attention_mask=np.ones(shape),
                audio_feature_lengths=np.ones(len(audio)),
            )

    class Model:
        def __init__(self):
            loads.append(self)
            encoder = SimpleNamespace(register_forward_hook=self.register)
            self.model = SimpleNamespace(whisper_encoder=encoder)

        def register(self, hook):
            self.hook = hook

        def to(self, target=None, *, dtype=None):
            if target is not None:
                assert target == device
            else:
                assert dtype == ("fp32" if device == "cpu" else "bf16")
            return self

        def eval(self):
            return self

        def generate(self, input_ids, **opts):
            self.hook(self, (input_ids,), None)
            batches.append(len(input_ids))
            return np.pad(input_ids, ((0, 0), (0, 1)), constant_values=opts["eos_token_id"])

    transformers = SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: Processor()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    (tmp_path / "README.md").write_text("请将音频转写为文本", encoding="utf-8")
    parts = {
        key: _silence(tmp_path / "speech" / key / "voice.wav", seconds)
        for key, seconds in [("1", 48), ("2", 1)]
    }
    (tmp_path / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
    updates = []
    monkeypatch.setattr(audio_worker, "emit", lambda *event: updates.append(event))
    audio_worker.run("moss", tmp_path, tmp_path, "en", device, cap)
    assert len(loads) == 1
    assert batches == expected
    assert updates[0:2] == [("moss", 0, 2), ("windows", 0, 3)]
    assert updates[-5:] == [
        ("windows", 3, 3),
        ("moss", 1, 2),
        ("windows", 0, 1),
        ("windows", 1, 1),
        ("moss", 2, 2),
    ]
    for key, starts in [("1", [0, 192_000, 384_000]), ("2", [0])]:
        rows = json.loads((tmp_path / "gpu" / key / "moss.json").read_bytes())
        assert [row["start"] for row in rows] == starts
        assert all(row["eos"] and not row["flags"] for row in rows)


@pytest.mark.parametrize(
    ("device", "cap", "expected"),
    [("cpu", "", 2), ("cuda", "", 8), ("cuda", "3", 3), ("cpu", "8", 2)],
)
def test_relisten_device_precision_and_limits(monkeypatch, tmp_path, device, cap, expected):
    torch = SimpleNamespace(float32="fp32", bfloat16="bf16")
    if device == "cuda":
        torch.cuda = SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda including_emulation: True
        )
    model = SimpleNamespace(eval=lambda: model, to=lambda target: target)

    def load(path, *, dtype, local_files_only):
        assert local_files_only and dtype == ("fp32" if device == "cpu" else "bf16")
        return model

    worker = SimpleNamespace(
        __file__=str(tmp_path / "worker.py"),
        torch=torch,
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: None),
        AutoModelForSpeechSeq2Seq=SimpleNamespace(from_pretrained=load),
    )
    calls = []
    monkeypatch.setitem(sys.modules, "worker", worker)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["relisten.py", str(tmp_path), "model", "ja", device, cap])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b'["test", []]\n')))
    monkeypatch.setattr(relisten, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(
        relisten,
        "request",
        lambda w, p, target, *args, batch_size: calls.append((target, batch_size)),
    )
    relisten.main()
    assert calls == [(device, expected)]


def test_relisten_cap_also_applies_to_recovery(monkeypatch, tmp_path):
    path = tmp_path / "input.wav"
    _silence(path, 1)
    worker = SimpleNamespace(np=np, repair=recovery.repair)
    calls = []

    def decode(worker, processor, model, audio, language, retry):
        calls.append((retry, len(audio)))
        return [recovery.Transcript("ok" if retry else "x " * 15, True) for _ in audio]

    monkeypatch.setattr(relisten, "_decode", decode)
    texts = relisten.request(
        worker, None, None, "en", str(path), [[0, 100], [300, 500]], batch_size=1
    )
    assert calls == [(False, 1), (False, 1), (True, 1), (True, 1)]
    assert texts == ["ok", "ok"]
