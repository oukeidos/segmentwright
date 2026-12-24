"""Project Cohere's token or word timestamps onto the original transcript."""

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


def _source_words(processor, text: str) -> Iterator[tuple[str, int, int]]:
    """Mirror the processor's normalized word split, retaining source offsets."""
    from tokenizers import PreTokenizedString, pre_tokenizers

    tokenizer = processor.tokenizer
    source = PreTokenizedString(text)
    source.normalize(tokenizer.backend_tokenizer.normalizer.normalize)
    splitter = pre_tokenizers.Metaspace(
        replacement=processor.word_start_token, prepend_scheme="never", split=True
    )
    splitter.pre_tokenize(source)
    for piece, (start, end), _ in source.get_splits():
        yield tokenizer.convert_tokens_to_string([piece]), start, end


def cohere_bounds(
    processor, text: str, lang: str, words, spaced: bool = False
) -> list[tuple[int, int]]:
    """Keep one original range per timed unit, consuming untimed punctuation too."""
    import regex

    targets = processor._alignment_targets(text, lang)[0]
    units = _source_words(processor, text) if spaced else _source_units(processor.tokenizer, text)
    # A composed character can point only to the first source code point.
    # Include the full original grapheme (e.g. a decomposed accent or Hangul).
    partial = {
        i: cluster.span()
        for cluster in regex.finditer(r"\X", text)
        for i in range(cluster.start() + 1, cluster.end())
    }
    bounds = []
    for (target, labels), (unit, start, end) in zip(targets, units, strict=True):
        if target != unit:
            raise CohereMappingError(
                f"Cohere target mismatch at offsets {start}:{end}. "
                "Check the Transformers revision in the Cohere worker setup.",
                end,
            )
        if labels:
            if start in partial:
                start = partial[start][0]
            if end in partial:
                end = partial[end][1]
            while start < end and text[start].isspace():
                start += 1
            if start == end:
                raise CohereMappingError(f"Empty Cohere source span at offset {start}", end)
            if len(bounds) >= len(words) or words[len(bounds)][0] != unit:
                kind = "word" if spaced else "timestamp"
                raise CohereMappingError(f"Cohere {kind} mismatch at offsets {start}:{end}", end)
            bounds.append((start, end))
    if len(bounds) != len(words):
        raise ValueError("Extra Cohere timestamps without source offsets")
    return bounds
