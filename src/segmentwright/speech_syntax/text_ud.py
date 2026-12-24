"""Isolated FP32 worker for turn-delimited analysis with UDMono."""

from __future__ import annotations

import json
import sys
from itertools import batched, pairwise


def _check_tree(heads: list[int]) -> None:
    """Require one root and a connected, acyclic tree for this sentence."""
    if heads.count(0) != 1 or any(head < 0 or head > len(heads) for head in heads):
        raise ValueError("Invalid UDMono sentence heads")
    reached = {0}
    for word in range(1, len(heads) + 1):
        chain = set()
        while word not in reached:
            if word in chain:
                raise ValueError("Cycle in UDMono sentence heads")
            chain.add(word)
            word = heads[word - 1]
        reached.update(chain)


def _append_turn(output: list, raw: str, start: int, doc, spans) -> None:
    """Map UD word and head indices back to document coordinates."""
    covered = bytearray(len(raw))
    for sentence, offsets in zip(doc, spans, strict=True):
        _check_tree([word.head for word in sentence.words])
        base = len(output)
        for token, (left, right) in zip(sentence.tokens, offsets, strict=True):
            if not 0 <= left < right <= len(raw) or (output and output[-1][1] > start + left):
                raise ValueError("UDMono surface tokens overlap or exceed their turn")
            # Expanded forms can change spelling. In that case every word
            # points to the shared surface token, without inventing offsets.
            split = token.is_mwt and "".join(w.form for w in token.words) == raw[left:right]
            cursor = left
            for word in token.words:
                end = cursor + len(word.form) if split else right
                if not cursor < end <= right or not word.deprel or not word.upos:
                    raise ValueError("Invalid UDMono word")
                head = base + word.head - 1 if word.head else -1
                output.append([start + cursor, start + end, head, word.deprel, word.upos])
                covered[cursor:end] = b"\x01" * (end - cursor)
                if split:
                    cursor = end
        if len(output) - base != len(sentence.words):
            raise ValueError("Incomplete UDMono token expansion")
    if any(not flag and not c.isspace() for c, flag in zip(raw, covered, strict=True)):
        raise ValueError("UDMono left text unaligned")


def parse(texts: dict, limits: dict, parse_turns, align) -> dict:
    """Batch the independent turns, then restore document offsets in input order."""
    turns = [
        (key, start, text[start:stop])
        for key, text in texts.items()
        for start, stop in pairwise(limits[key])
        if text[start:stop].strip()
    ]
    output = {key: [] for key in texts}
    if turns:
        docs = parse_turns([raw for _, _, raw in turns])
        for (key, start, raw), doc in zip(turns, docs, strict=True):
            _append_turn(output[key], raw, start, doc, align(raw, doc))
    return output


def _segment_batch(model, aligner, batch):
    """Give both residual convolutions the zero boundary of an unpadded turn."""
    import torch

    args = (aligner.prefix, aligner.suffix, aligner.tok.pad_token_id or 0)
    lengths = [len(features[0]) for _, features in batch]
    if min(lengths) == max(lengths):
        return model(batch, *args)[0]

    # Attention masking does not mask character embeddings. The first convolution
    # can write into padding again, so clear the tail before *each* convolution.
    positions = torch.arange(max(lengths), device=model.device)
    padding = positions >= torch.tensor(lengths, device=model.device)[:, None, None]

    def mask_tail(layer, inputs):
        return (inputs[0].masked_fill(padding, 0),)

    with (
        model.conv1.register_forward_pre_hook(mask_tail),
        model.conv2.register_forward_pre_hook(mask_tail),
    ):
        return model(batch, *args)[0]


def _windows(blocks, labels, model, aligner):
    """Yield independent UDMono windows and writable views of their owned characters."""
    from udmono import segment
    from udmono.rawtext import RawDoc

    width = model.cfg["max_len"] - len(aligner.prefix) - len(aligner.suffix)
    for i in sorted(range(len(blocks)), key=lambda i: len(blocks[i])):
        doc = segment.prepare(RawDoc(blocks[i], aligner.tok))
        if not doc.ids:
            continue
        for token, left, right, start, stop in doc.predict_windows(width):
            ids = doc.ids[token : token + width]
            features = segment.char_feats(doc, token, token + len(ids), left, right)
            yield (ids, features), memoryview(labels[i])[start:stop], start - left


def _parse_turns(turns, pipeline):
    """Activate each adapter once, preserving the turn and sentence hierarchy."""
    from udmono import segment
    from udmono.formats import chunk_bounds

    blocks = []
    owners = []
    for index, raw in enumerate(turns):
        for start, stop in pairwise(chunk_bounds(raw)):
            blocks.append(raw[start:stop])
            owners.append(index)
    labels = [bytearray(len(block)) for block in blocks]
    model, aligner = pipeline.segmenter()
    model.float().eval()
    for batch in batched(_windows(blocks, labels, model, aligner), pipeline.batch_size):
        logits = _segment_batch(model, aligner, [item for item, _, _ in batch])
        for (_, target, offset), row in zip(batch, logits.argmax(-1).tolist(), strict=True):
            target[:] = bytes(row[offset : offset + len(target)])

    sentences = []
    counts = [0] * len(turns)
    for raw, tags, index in zip(blocks, labels, owners, strict=True):
        doc = segment.to_conllu(raw, segment.decode(raw, tags))
        counts[index] += len(doc)
        sentences.extend(doc)
    # Use the guarded parser directly. Pipeline.__call__ would enable BF16
    # autocast on recent GPUs and switch the shared adapter twice per turn.
    parser, aligner = pipeline.parser()
    parser.float().eval()
    # Some older caches include the optional training lemma dictionary.
    # We use word forms, UPOS and dependencies, never the corrected lemmas.
    parser.lexicon = None
    parsed = parser.predict_sentences(sentences, aligner, pipeline.batch_size)
    if len(parsed) != len(sentences):
        raise ValueError("Incomplete UDMono sentence batch")
    pos = 0
    for count in counts:
        yield parsed[pos : pos + count]
        pos += count


def run(request: dict) -> dict:
    from importlib.metadata import version

    import torch

    device = request["device"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "UDMono needs a visible GPU and CUDA-enabled PyTorch. Check "
                "SEGMENTWRIGHT_UDMONO_PYTHON or install the udmono-cuda environment."
            )
        torch.empty(1, device=device)
    elif device != "cpu":
        raise ValueError(f"Unsupported UDMono device {device!r}")
    # The padding guard targets the two Conv1d blocks in the pinned release.
    for name, expected in (("udmono", "0.3.0"), ("transformers", "5.6.0"), ("peft", "0.19.1")):
        if version(name) != expected:
            raise RuntimeError(f"UDMono worker requires {name}=={expected}")
    from udmono import Pipeline
    from udmono.rawtext import align

    pipeline = Pipeline(models=request["models"], device=device, batch_size=16)
    if not request["texts"]:
        # Force lazy runtime imports during preflight, without allocating the encoder.
        from peft import LoraConfig  # noqa: F401
        from transformers import XLMRobertaModel  # noqa: F401

        if request["pack"] not in pipeline.available:
            raise ValueError(f"Missing UDMono pack {request['pack']}")
        return {}

    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    pipeline.load(request["pack"])
    with torch.no_grad():
        return parse(
            request["texts"], request["limits"], lambda turns: _parse_turns(turns, pipeline), align
        )


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin.buffer)), sys.stdout)
