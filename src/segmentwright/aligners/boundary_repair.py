"""Single-aligner inward boundary repair, using only timestamps and VAD pauses."""

from collections.abc import Callable, Sequence

TimeRange = Sequence[float]
WindowAligner = Callable[[float, float, Sequence[str]], Sequence[Sequence[float | None]]]


def repair_boundary(
    lines: Sequence[str],
    i: int,
    spans: Sequence[TimeRange],
    tokens: Sequence[TimeRange],
    pauses: Sequence[TimeRange],
    align: WindowAligner,
) -> list[float]:
    """Return the cue span, shortening an edge only after same-model confirmation.

    Times are seconds on the source timeline. The callback aligns its supplied
    lines within a clipped audio window and returns one absolute span per line.
    Tokens belong to cue i. Pauses are the gaps between detected speech regions.
    """
    raw = spans[i]
    if len(tokens) < 3 or i == 0 or i + 1 == len(lines):
        return list(raw)
    gaps = [
        (right[0] - left[1], k)
        for k, (left, right) in enumerate(zip(tokens, tokens[1:], strict=False), 1)
        if right[0] - left[1] >= 1
        and any(min(right[0], b) - max(left[1], a) >= 0.25 for a, b in pauses)
    ]
    if not gaps:
        return list(raw)
    _, k = max(gaps)
    if 2 * k == len(tokens):
        return list(raw)
    side = int(2 * k > len(tokens))
    a, b = (raw[0], tokens[k - 1][1]) if side else (tokens[k][0], raw[1])

    def estimate(lo, hi, words, index):
        rows = align(lo, hi, words)
        if len(rows) != len(words) or any(x is None or y is None or y <= x for x, y in rows):
            return None
        if any(left[1] > right[0] + 0.001 for left, right in zip(rows, rows[1:], strict=False)):
            return None
        return rows[index]

    local = estimate(a - 1, b + 1, [lines[i]], 0)
    wide = estimate(spans[i - 1][0] - 0.5, spans[i + 1][1] + 0.5, lines[i - 1 : i + 2], 1)
    if local is None:
        return list(raw)

    def inward(t):
        return raw[0] < t < raw[1] and abs(raw[side] - t) >= 1

    if (
        wide
        and max(abs(x - y) for x, y in zip(local, wide, strict=True)) <= 0.4
        and inward(wide[side])
    ):
        value = wide[side]
    else:
        values = []
        for pad in (0.5, 1.0, 2.0):
            lo, hi = (a - 1, b + pad) if side else (a - pad, b + 1)
            edge = local if pad == 1 else estimate(lo, hi, [lines[i]], 0)
            if not edge or (hi - edge[1] if side else edge[0] - max(0, lo)) <= 0.16:
                return list(raw)
            values.append(edge[side])
        joint = (
            estimate(a - 1, spans[i + 1][1] + 0.5, lines[i : i + 2], 0)
            if side
            else estimate(spans[i - 1][0] - 0.5, b + 1, lines[i - 1 : i + 1], 1)
        )
        if not joint:
            return list(raw)
        value = joint[side]
        if max(values + [value]) - min(values + [value]) > 0.4 or not inward(value):
            return list(raw)
    result = list(raw)
    result[side] = value
    return result
