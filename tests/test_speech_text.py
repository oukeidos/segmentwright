"""Synthetic, offline checks for original text offsets and worker isolation."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from segmentwright.speech_syntax import text, text_horizon, text_models, text_ud


def test_unicode_view_omits_stops_without_shifting_original_offsets():
    clean, offsets, sites = text_horizon._view("WAX. Tide")
    assert clean == "WAX Tide"
    assert sites == {3: 4}
    assert offsets == [0, 1, 2, 3, 3, 4, 5, 6, 7, 8]
    assert text_horizon._view("It's 5.3。青")[0] == "It's 5.3青"
    assert text_horizon._view("İ. É")[0] == "İ É"
    assert text_horizon.boundaries("🧑‍🚀雨") == {3}
    assert text_horizon.boundaries("a\u0301B。木") == {4}
    assert text_horizon.boundaries("S-T 6.3, Q") == {3, 8}


def test_horizon_requires_a_token_end_in_both_views():
    markers = text_horizon.Markers(101, 102, 0)
    encodings = iter(
        [
            SimpleNamespace(ids=[9, 10, 11], offsets=[(0, 1), (1, 3), (3, 4)]),
            SimpleNamespace(ids=[9, 10, 11], offsets=[(0, 1), (1, 3), (3, 4)]),
            SimpleNamespace(ids=[9, 12], offsets=[(0, 1), (1, 4)]),
        ]
    )

    def encode(value, *, add_special_tokens):
        assert value == "月森波川" and not add_special_tokens
        return next(encodings)

    result, queries = text_horizon._plan("月森。波川！", SimpleNamespace(encode=encode), markers)
    assert result["text"] == "月森。波川！"
    assert queries == [((101, 9, 10, 11, 102), "1", 1)]
    assert result["scores"]["2"]["inside"] == 1
    assert result["scores"]["3"]["inside"] == 0
    assert result["scores"]["4"] == {"inside": 0, "p": None}


def test_horizon_checks_no_mark_label_before_loading_weights(monkeypatch, tmp_path):
    tokenizer = SimpleNamespace(
        no_padding=lambda: None, no_truncation=lambda: None, token_to_id=lambda token: 0
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tokenizer)),
    )
    config = SimpleNamespace(num_labels=6, id2label=["0", ".", ",", "?", "-", ":"])
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            ModernBertConfig=SimpleNamespace(from_dict=lambda _: config),
            ModernBertForTokenClassification=None,
        ),
    )
    monkeypatch.setattr("importlib.metadata.version", lambda _: "4.57.6")
    tokens = dict.fromkeys(("cls_token", "sep_token", "pad_token"), "x")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokens))
    rope = dict.fromkeys(("full_attention", "sliding_attention"), {"rope_theta": 42})
    (tmp_path / "config.json").write_text(json.dumps({"rope_parameters": rope}))
    text_horizon._load(tmp_path, "cpu", check_only=True)
    config.id2label.reverse()
    with pytest.raises(ValueError, match="punctuation labels"):
        text_horizon._load(tmp_path, "cpu", check_only=True)


def test_horizon_reuses_equal_windows_but_returns_each_raw_probability(monkeypatch):
    torch = pytest.importorskip("torch")
    markers = text_horizon.Markers(101, 102, 0)
    tokenizer = SimpleNamespace(
        encode=lambda s, **kw: SimpleNamespace(
            ids=list(range(5, 5 + len(s))), offsets=[(i, i + 1) for i in range(len(s))]
        )
    )

    def model(input_ids, attention_mask):
        assert input_ids.tolist() == [[101, 5, 6, 102, 0], [101, 5, 6, 7, 102]]
        assert attention_mask.tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
        logits = torch.zeros((2, 5, 6))
        # Horizon has one no-mark class, then period, comma, question, dash, colon.
        logits[0, 1] = torch.tensor([5, 1, 1, 1, 1, 1]).float().log()
        logits[1, 2] = torch.tensor([1, 1, 1, 1, 4, 2]).float().log()
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    monkeypatch.setattr(text_horizon, "_load", lambda *_: (tokenizer, markers, model))
    results = text_horizon.run(
        {"device": "cpu", "models": ".", "texts": {"0": "青空", "1": "青空", "2": "青空駅"}}
    )
    assert results["0"] == results["1"]
    assert results["0"]["scores"]["1"]["p"] == pytest.approx(0.5)
    assert results["2"]["scores"]["1"]["p"] == pytest.approx(5 / 6)
    assert results["2"]["scores"]["2"]["p"] == pytest.approx(0.9)


def test_udmono_turns_head_offsets_and_expanded_words():
    turns = []

    def pipeline(value):
        turns.append(value)
        words = [
            SimpleNamespace(form="a", head=2, deprel="det", upos="DET"),
            SimpleNamespace(form="b", head=0, deprel="root", upos="NOUN"),
        ]
        return [SimpleNamespace(tokens=[SimpleNamespace(is_mwt=True, words=words)], words=words)]

    rows = text_ud.parse(
        {"t": "ab  x"},
        {"t": [0, 2, 4, 5]},
        lambda values: map(pipeline, values),
        lambda s, doc: [[(0, len(s))]],
    )["t"]
    assert turns == ["ab", "x"]
    assert rows == [
        [0, 1, 1, "det", "DET"],
        [1, 2, -1, "root", "NOUN"],
        [4, 5, 3, "det", "DET"],
        [4, 5, -1, "root", "NOUN"],
    ]


@pytest.mark.parametrize("heads", [[0, 0], [0, 3], [0, 3, 2]])
def test_udmono_rejects_invalid_trees(heads):
    with pytest.raises(ValueError, match="heads"):
        text_ud._check_tree(heads)


def test_udmono_rejects_unmapped_text_and_invalid_turns():
    with pytest.raises(ValueError, match="unaligned"):
        text_ud.parse({"t": "a"}, {"t": [0, 1]}, lambda _: [[]], lambda *_: [])
    with pytest.raises(ValueError, match="per document"):
        text.dependencies({"0": "a"}, {}, "ja")
    for cuts in [[], [1], [0, True], [0, 1, 1]]:
        with pytest.raises(ValueError, match="limits"):
            text.dependencies({"0": "a"}, {"0": cuts}, "en")
    with pytest.raises(ValueError, match="Unsupported"):
        text.punctuation({"0": "a"}, "unknown")


def test_download_pins_revision_and_refuses_a_changed_file(monkeypatch, tmp_path):
    sample = b"synthetic"
    name = text_models.HORIZON
    monkeypatch.setattr(
        text_models, "FILES", {name: {"sample": hashlib.sha256(sample).hexdigest()}}
    )

    def download(repo_id, filename, revision, local_dir):
        assert (repo_id, revision) == (name, text_models.REVISIONS[name])
        local_dir.mkdir(parents=True, exist_ok=False)
        (local_dir / filename).write_bytes(sample)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    text_models.install(tmp_path)
    text_models.install(tmp_path)
    (tmp_path / name / "sample").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        text_models.install(tmp_path)


def test_worker_checks_both_environments_in_isolation(monkeypatch, tmp_path):
    checks = []
    monkeypatch.setenv("SEGMENTWRIGHT_SPEECH_TEXT_MODELS", str(tmp_path))
    monkeypatch.setenv("SEGMENTWRIGHT_UDMONO_PYTHON", sys.executable)
    monkeypatch.setenv("HF_TOKEN", "unused")
    monkeypatch.setattr(
        text_models, "verify", lambda root, name, **kw: checks.append((name, kw.get("pack")))
    )

    def run(args, *, input, cwd, env, capture_output):
        assert cwd == tmp_path and capture_output
        assert "-IB" in args and env["HF_HUB_OFFLINE"] == "1" and "HF_TOKEN" not in env
        request = json.loads(input)
        assert request["device"] == "cpu" and env["CUDA_VISIBLE_DEVICES"] == ""
        if Path(args[-1]).name == "text_ud.py":
            assert request["pack"] == "en_ewt"
        return SimpleNamespace(returncode=0, stdout=b"{}")

    monkeypatch.setattr(text.subprocess, "run", run)
    text.preflight("en", device="cpu")
    assert checks == [(text_models.UDMONO, "en_ewt"), (text_models.HORIZON, None)]
    with pytest.raises(RuntimeError, match="Incomplete"):
        text.punctuation({"0": "test"}, "ja", device="cpu")
