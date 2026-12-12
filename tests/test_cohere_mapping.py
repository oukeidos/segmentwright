from types import SimpleNamespace

import pytest

from segmentwright.aligners.cohere_mapping import cohere_bounds


def byte_pieces(char, index):
    return [(f"<0x{byte:02X}>", (index, index + 1)) for byte in char.encode()]


class Tokenizer:
    """Recorded piece/offset pairs without the optional Transformers runtime."""

    def __init__(self, pairs):
        self.pairs = pairs

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping

        class Encoding(dict):
            def tokens(self):
                return self["pieces"]

        pieces, offsets = zip(*self.pairs, strict=True)
        return Encoding(pieces=pieces, offset_mapping=offsets)

    def convert_tokens_to_string(self, pieces):
        if pieces[0].startswith("<0x"):
            return bytes(int(p[3:5], 16) for p in pieces).decode()
        return "".join(pieces).removeprefix("▁")


def project(text, pieces, targets, timed):
    processor = SimpleNamespace(
        tokenizer=Tokenizer(pieces),
        _alignment_targets=lambda text, lang: (targets, [], 0),
    )
    return cohere_bounds(processor, text, "ja", [(word, 0.0, 1.0) for word in timed])


def test_consecutive_byte_characters_do_not_shift_next_line():
    pieces = [
        ("▁", (0, 1)),
        *byte_pieces("嫉", 0),
        *byte_pieces("妬", 1),
        ("?", (2, 3)),
        ("▁", (3, 4)),
        ("何", (4, 5)),
        ("って", (5, 7)),
    ]
    targets = [
        ("", []),
        ("嫉", [1, 2, 3]),
        ("妬", [4, 5, 6]),
        ("?", []),
        ("", []),
        ("何", [7]),
        ("って", [8]),
    ]
    assert project("嫉妬? 何って", pieces, targets, ["嫉", "妬", "何", "って"]) == [
        (0, 1),
        (1, 2),
        (4, 5),
        (5, 7),
    ]


def test_normalized_pieces_can_share_a_source_character():
    pieces = [("▁2", (0, 1)), *((p, (1, 2)) for p in "株式会社"), *byte_pieces("𠮷", 2)]
    words = list("2株式会社𠮷")
    assert project("２㍿𠮷", pieces, [(w, [1]) for w in words], words) == [
        (0, 1),
        (1, 2),
        (1, 2),
        (1, 2),
        (1, 2),
        (2, 3),
    ]


def test_untimed_byte_character_keeps_its_place():
    pieces = [*byte_pieces("🐱", 0), ("はい", (1, 3))]
    assert project("🐱はい", pieces, [("🐱", []), ("はい", [1])], ["はい"]) == [(1, 3)]


def test_old_processor_dropping_byte_labels_is_rejected():
    with pytest.raises(ValueError, match="Transformers revision"):
        project("嫉", byte_pieces("嫉", 0), [("�", [])] * 3, [])


@pytest.mark.parametrize("timed", [[], ["別"], ["嫉", "余"]])
def test_missing_mismatched_and_extra_timestamps_are_rejected(timed):
    with pytest.raises(ValueError, match="timestamp"):
        project("嫉", byte_pieces("嫉", 0), [("嫉", [1])], timed)
