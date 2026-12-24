"""Isolated CPU worker for turn-delimited analysis with UDMono."""

from __future__ import annotations

import json
import sys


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
            if not 0 <= left < right <= len(raw) or (output and output[-1][0] > start + left):
                raise ValueError("UDMono token exceeds its turn")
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


def parse(text: str, limits: list[int], pipeline, align) -> list:
    tokens: list = []
    for start, stop in zip(limits[:-1], limits[1:], strict=True):
        turn = text[start:stop]
        if turn.strip():
            doc = pipeline(turn)
            _append_turn(tokens, turn, start, doc, align(turn, doc))
    return tokens


def run(request: dict) -> dict:
    import torch
    from udmono import Pipeline
    from udmono.rawtext import align

    torch.set_num_interop_threads(1)
    pipeline = Pipeline(models=request["models"], device="cpu", batch_size=16)
    pipeline.load(request["pack"])
    return {
        key: parse(text, request["limits"][key], pipeline, align)
        for key, text in request["texts"].items()
    }


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin.buffer)), sys.stdout)
