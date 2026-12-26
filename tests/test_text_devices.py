"""Synthetic checks for isolated worker routing and cross-turn FP32 inference."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from segmentwright.speech_syntax import text, text_horizon, text_models, text_ud


@pytest.mark.parametrize(
    ("device", "venv"), [("cuda", "udmono-cuda"), ("cpu", "udmono"), ("cpu", "udmono-cuda")]
)
def test_workers_use_matching_environments(monkeypatch, tmp_path, device, venv):
    python = tmp_path / ".cache" / "segmentwright" / venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SEGMENTWRIGHT_UDMONO_PYTHON", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(text_models, "verify", lambda *args, **kw: None)
    calls = []

    def run(args, *, input, env, **kwargs):
        request = json.loads(input)
        assert request["device"] == device
        assert env["CUDA_VISIBLE_DEVICES"] == ("2" if device == "cuda" else "")
        calls.append((Path(args[-1]).name, Path(args[0])))
        output = dict.fromkeys(request["texts"], [])
        return SimpleNamespace(returncode=0, stdout=json.dumps(output).encode())

    monkeypatch.setattr(text.subprocess, "run", run)
    if device == "cuda":
        text.preflight("ja")
    else:
        text.preflight("ja", device=device)
    text.dependencies({"x": "a"}, {"x": [0, 1]}, "en", device=device)
    text.punctuation({"x": "a"}, "en", device=device)
    assert calls == [("text_ud.py", python), ("text_horizon.py", Path(sys.executable))] * 2


def test_bad_device_fails_before_worker_launch():
    with pytest.raises(ValueError, match="device"):
        text.preflight("en", device="auto")


@pytest.mark.parametrize("worker", [text_ud, text_horizon])
def test_cuda_never_silently_falls_back_to_cpu(worker, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA-enabled"):
        worker.run({"device": "cuda", "texts": {}})


def test_cpu_preflight_skips_cuda_and_checkpoint_loading(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = []

    def load(folder, device, *, check_only):
        assert check_only and device == "cpu"
        seen.append("horizon")

    def pipeline(**kw):
        assert kw["device"] == "cpu"
        seen.append("udmono")
        return SimpleNamespace(available={"en_ewt": {}})

    versions = {"udmono": "0.3.0", "transformers": "5.6.0", "peft": "0.19.1"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("Unexpected CUDA probe"))
    monkeypatch.setattr("importlib.metadata.version", versions.__getitem__)
    monkeypatch.setattr(text_horizon, "_load", load)
    monkeypatch.setitem(sys.modules, "udmono", SimpleNamespace(Pipeline=pipeline))
    monkeypatch.setitem(sys.modules, "udmono.rawtext", SimpleNamespace(align=None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(XLMRobertaModel=None))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=None))
    request = {"device": "cpu", "texts": {}, "models": ".", "pack": "en_ewt"}
    assert text_horizon.run(request) == text_ud.run(request) == {}
    assert seen == ["horizon", "udmono"]


def test_padding_cannot_modify_short_turn_logits_or_leak_hooks():
    torch = pytest.importorskip("torch")

    class Encoder:
        device = "cpu"

        def __init__(self):
            self.conv1 = torch.nn.Conv1d(1, 1, 3, padding=1)
            self.conv2 = torch.nn.Conv1d(1, 1, 3, padding=1)
            for conv in (self.conv1, self.conv2):
                torch.nn.init.ones_(conv.weight)
                torch.nn.init.ones_(conv.bias)

        def __call__(self, batch, *args):
            width = max(len(feats[0]) for _, feats in batch)
            # Padded characters have nonzero embeddings, even with attention masking.
            x = torch.ones(len(batch), 1, width)
            for conv in (self.conv1, self.conv2):
                x = x + conv(x)
            return x.transpose(1, 2), None

    model = Encoder()
    aligner = SimpleNamespace(prefix=[], suffix=[], tok=SimpleNamespace(pad_token_id=0))
    # Both sequences have one token, but the convolutions see different character counts.
    batch = [([1], [[0] * n]) for n in (2, 7)]
    raw = model(batch)[0]
    grouped = text_ud._segment_batch(model, aligner, batch)
    for i, item in enumerate(batch):
        solo = text_ud._segment_batch(model, aligner, [item])
        assert torch.equal(solo[0], grouped[i, : solo.shape[1]])
    assert not torch.equal(grouped[0, :2], raw[0, :2])
    assert torch.equal(model(batch)[0], raw)


def test_batch_restores_overlapping_windows_turns_and_sentences(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    class RawDoc:
        def __init__(self, raw, tokenizer):
            self.ids = list(map(int, raw))

        def predict_windows(self, width):
            assert width == 4
            if len(self.ids) == 6:
                yield 0, 0, 4, 0, 3
                yield 2, 2, 6, 3, 6
            else:
                yield 0, 0, len(self.ids), 0, len(self.ids)

    def segment_batch(model, aligner, batch):
        calls.append([ids for ids, _ in batch])
        result = torch.zeros(len(batch), 4, 3)
        for i, (ids, _) in enumerate(batch):
            for j, digit in enumerate(ids):
                result[i, j, digit] = 1
        return result

    def decode(raw, tags):
        assert list(tags) == list(map(int, raw))
        return list(raw)

    class Stage:
        cfg = {"max_len": 4}

        def float(self):
            return self

        def eval(self):
            return self

        def predict_sentences(self, sentences, aligner, size):
            assert size == 2 and not torch.is_grad_enabled()
            calls.append("parsed")
            return sentences

    segment = SimpleNamespace(
        prepare=lambda doc: doc,
        char_feats=lambda *args: None,
        decode=decode,
        to_conllu=lambda raw, doc: doc,
    )
    monkeypatch.setitem(sys.modules, "udmono", SimpleNamespace(segment=segment))
    monkeypatch.setitem(sys.modules, "udmono.rawtext", SimpleNamespace(RawDoc=RawDoc))
    monkeypatch.setitem(
        sys.modules, "udmono.formats", SimpleNamespace(chunk_bounds=lambda text: (0, len(text)))
    )
    monkeypatch.setattr(text_ud, "_segment_batch", segment_batch)
    aligner = SimpleNamespace(prefix=[], suffix=[], tok=None)
    pipeline = SimpleNamespace(
        segmenter=lambda: (Stage(), aligner), parser=lambda: (Stage(), aligner), batch_size=2
    )
    turns = ["121201", "01", "0"]
    with torch.no_grad():
        docs = list(text_ud._parse_turns(turns, pipeline))
    assert docs == list(map(list, turns))
    assert calls == [[[0], [0, 1]], [[1, 2, 1, 2], [1, 2, 0, 1]], "parsed"]
