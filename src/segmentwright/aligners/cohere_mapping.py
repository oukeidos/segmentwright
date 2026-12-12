"""Project Cohere's character-level alignment targets onto the original transcript."""

from collections.abc import Iterator
from itertools import groupby
from operator import itemgetter


class CohereMappingError(ValueError):
    def __init__(self, message: str, end: int):
        super().__init__(message)
        self.end = end


def _source_units(tokenizer, text: str) -> Iterator[tuple[str, int, int]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    pieces = zip(encoded.tokens(), encoded["offset_mapping"], strict=True)
    for (start, end), group in groupby(pieces, key=itemgetter(1)):
        # A space marker or several normalized tokens (e.g. ㍿ → 株式会社) can
        # also share an offset. Only byte fallback pieces decode together.
        tokens = (piece for piece, _ in group)
        for is_bytes, run in groupby(tokens, key=lambda piece: piece.startswith("<0x")):
            if is_bytes:
                for char in tokenizer.convert_tokens_to_string(list(run)):
                    yield char, start, end
            else:
                for piece in run:
                    yield tokenizer.convert_tokens_to_string([piece]), start, end


def cohere_bounds(processor, text: str, lang: str, words) -> list[tuple[int, int]]:
    """Keep one original range per timed unit, consuming untimed punctuation too."""
    targets = processor._alignment_targets(text, lang)[0]
    units = _source_units(processor.tokenizer, text)
    bounds = []
    for (target, labels), (unit, start, end) in zip(targets, units, strict=True):
        if target != unit:
            raise CohereMappingError(
                f"Cohere target mismatch at offsets {start}:{end}. "
                "Check the Transformers revision in the Cohere worker setup.",
                end,
            )
        if labels:
            if len(bounds) >= len(words) or words[len(bounds)][0] != unit:
                raise CohereMappingError(f"Cohere timestamp mismatch at offsets {start}:{end}", end)
            bounds.append((start, end))
    if len(bounds) != len(words):
        raise ValueError("Extra Cohere timestamps without source offsets")
    return bounds
