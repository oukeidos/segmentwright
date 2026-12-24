"""Local punctuation queries over original Unicode code-point offsets."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import batched
from pathlib import Path
from typing import NamedTuple

if __package__:
    from ._solver.unicode import CONT, TERMINAL, View, interior, terminal
    from ._solver.unicode import boundaries as boundaries
else:
    # The text model runs in an isolated interpreter. Use the same Unicode
    # boundary policy as the layout worker, including nonbreaking characters.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from segmentwright.speech_syntax._solver.unicode import (
            CONT,
            TERMINAL,
            View,
            interior,
            terminal,
        )
        from segmentwright.speech_syntax._solver.unicode import (
            boundaries as boundaries,
        )
    finally:
        sys.path.pop(0)

# Fixed inference budgets. Reserve room for the two sequence markers.
_CONTEXT = 64
_TOKEN_LIMIT = 250 - 2
_BATCH_SIZE = 64


class Markers(NamedTuple):
    cls: int
    sep: int
    pad: int


def _view(text: str) -> tuple[str, list[int], dict[int, int]]:
    """Lowercase without length changes. Keep an offset for every removed stop."""
    clean = []
    offsets = [0]
    for i, char in enumerate(text):
        stop = TERMINAL.fullmatch(char) or CONT.fullmatch(char)
        if not stop or interior(text, i):
            lower = char.lower()
            clean.append(lower if len(lower) == 1 else char)
        offsets.append(len(clean))
    # Use the same canonical position per lexical gap as the acoustic graph.
    # Punctuation can otherwise give a single gap two different offsets.
    positions = {offsets[i]: i for i in View(text).slots.values() if 0 < offsets[i] < len(clean)}
    return "".join(clean), offsets, positions


def _plan(text: str, tokenizer, markers: Markers) -> tuple[dict, list]:
    clean, offsets, positions = _view(text)
    document = tokenizer.encode(clean, add_special_tokens=False)
    if not set(markers).isdisjoint(document.ids):
        raise ValueError("Transcript contains a reserved punctuation model token")
    ends = {end for start, end in document.offsets if end > start}
    inside = {i for start, end in document.offsets for i in range(start + 1, end)} - ends
    scores = {}
    for i in range(1, len(text)):
        internal = (
            offsets[i] in inside
            and not text[i - 1].isspace()
            and not text[i].isspace()
            and not terminal(text, i - 1)
        )
        scores[str(i)] = {"inside": int(internal), "p": None}

    queries = []
    for offset, original in positions.items():
        if offset not in ends:
            continue
        left = max(0, offset - _CONTEXT)
        local = tokenizer.encode(clean[left : offset + _CONTEXT], add_special_tokens=False)
        # Local tokenization may disagree with the document or emit several
        # subword pieces ending at the same code point. Read the last one.
        matches = [i for i, (a, b) in enumerate(local.offsets) if a < b and b + left == offset]
        if not matches:
            continue
        index = matches[-1]
        start = max(0, min(index - _TOKEN_LIMIT // 2, len(local.ids) - _TOKEN_LIMIT))
        window = (markers.cls, *local.ids[start : start + _TOKEN_LIMIT], markers.sep)
        if markers.pad in window:
            raise ValueError("Unexpected padding token in punctuation query")
        queries.append((window, str(original), index - start + 1))
    return {"text": text, "scores": scores}, queries


def _load(folder: Path, device: str, *, check_only: bool = False):
    from importlib.metadata import version

    from tokenizers import Tokenizer

    if version("transformers") != "4.57.6":
        raise RuntimeError("Kaname requires transformers==4.57.6 in the main environment")
    from transformers import ModernBertConfig, ModernBertForTokenClassification

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokens = json.loads((folder / "tokenizer_config.json").read_bytes())
    markers = Markers(*(tokenizer.token_to_id(tokens[name + "_token"]) for name in Markers._fields))
    settings = json.loads((folder / "config.json").read_bytes())
    config = ModernBertConfig.from_dict(settings)
    # Transformers 4 expects separate scalar rotation bases. The checkpoint
    # stores both settings by attention type.
    rope = settings["rope_parameters"]
    config.global_rope_theta = rope["full_attention"]["rope_theta"]
    config.local_rope_theta = rope["sliding_attention"]["rope_theta"]
    config.reference_compile = False
    classes = ("O", "COMMA", "PERIOD", "QUESTION", "EXCLAIM", "COLON")
    expected = [f"{label}|{case}" for label in classes for case in ("lc", "uc")]
    if [config.id2label[i] for i in range(config.num_labels)] != expected:
        raise ValueError("Unsupported punctuation and casing labels")
    if check_only:
        return
    model, info = ModernBertForTokenClassification.from_pretrained(
        folder,
        config=config,
        local_files_only=True,
        output_loading_info=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    if any(info.values()):
        raise ValueError("Incompatible punctuation checkpoint")
    return tokenizer, markers, model.float().eval().to(device)


def run(request: dict) -> dict:
    import torch

    device = request["device"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Kaname needs CUDA-enabled PyTorch and a visible GPU in the main env"
            )
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Speech editing requires native CUDA BF16. Use --device cpu.")
        torch.empty(1, device=device)
    elif device != "cpu":
        raise ValueError(f"Unsupported Kaname device {device!r}")
    if not request["texts"]:
        _load(Path(request["models"]), device, check_only=True)
        return {}
    torch.set_float32_matmul_precision("highest")
    results = {}
    pending = defaultdict(list)
    tokenizer, markers, model = _load(Path(request["models"]), device)
    for key, text in request["texts"].items():
        results[key], queries = _plan(text, tokenizer, markers)
        for window, position, index in queries:
            pending[window].append((key, position, index))

    with torch.inference_mode():
        for batch in batched(sorted(pending, key=lambda seq: (len(seq), seq)), _BATCH_SIZE):
            width = max(map(len, batch))
            ids = [seq + (markers.pad,) * (width - len(seq)) for seq in batch]
            x = torch.tensor(ids, device=device)
            logits = model(input_ids=x, attention_mask=x.ne(markers.pad).long()).logits
            # Sum over casing first, then over all non-empty punctuation classes.
            probs = logits.float().softmax(-1).unflatten(-1, (-1, 2)).sum(-1)
            for window, rows in zip(batch, probs.cpu().tolist(), strict=True):
                for key, position, index in pending[window]:
                    results[key]["scores"][position]["p"] = sum(rows[index][1:])
    return results


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin.buffer)), sys.stdout, allow_nan=False)
