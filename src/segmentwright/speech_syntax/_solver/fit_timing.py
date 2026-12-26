"""Redistribute display time jointly, keeping the selected text and turns fixed."""

from itertools import chain

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from ..reading import allowance

_ALIGNMENT_MARGIN_MS = 120


def _targets(start, end, spans, neighbors):
    """Limit outward moves to the nearest speech belonging to another cue."""
    if not spans:
        return start, end
    first = min(a for a, _ in spans)
    last = max(b for _, b in spans)
    before = max(0, first - _ALIGNMENT_MARGIN_MS)
    left, right = start, end
    if start > first + _ALIGNMENT_MARGIN_MS:
        left = first
    elif before - start > _ALIGNMENT_MARGIN_MS or before < start <= first:
        left = before
    if end < last - _ALIGNMENT_MARGIN_MS:
        right = last
    elif end > last:
        right = last

    for a, b in neighbors:
        if left < start and a < start:
            left = max(left, min(start, b))
        if right > end and b > end:
            right = min(right, max(end, a))
    return left, right


def _coverage(start, end, a, b):
    return max(0, min(b, end) - max(a, start))


def fit_timing(source, path, rate, layout):
    """Optimize starts, ends and nonnegative reading deficits in milliseconds.

    The display path is feasible with zero deficits. Prioritize recovering speech,
    charge half that amount for using reading time, and charge a small amount
    for giving up padding. An ordering term resolves otherwise equal moves.
    """
    count = len(path)
    spans = [
        [
            (a, b)
            for pos in range(left, right)
            if source.text[pos].isalnum()
            for a, b in source.voice[pos]
            if a < b
        ]
        for left, right, *_ in path
    ]
    weights, bounds, deficits = [], [], []
    indices, values, offsets, rhs = [], [], [0], []

    def require(limit, *coefficients):
        for col, value in coefficients:
            indices.append(col)
            values.append(value)
        offsets.append(len(values))
        rhs.append(limit)

    for i, (left, right, start, end, _) in enumerate(path):
        speech = spans[i]
        others = chain(spans[i - 1] if i else (), spans[i + 1] if i + 1 < count else ())
        a, b = _targets(start, end, speech, others)
        early = a < start and any(x < start for x, _ in speech)
        late = b > end and any(y > end for _, y in speech)
        for old, target, recover in ((start, a, early), (end, b, late)):
            bounds.append((min(old, target), max(old, target)))
            weight = (4 if recover else -0.25) - 1e-8 * len(weights) / (2 * count)
            weights.append(weight if old > target else -weight)

        floor = max(layout.min_ms, min(1000, end - start))
        deficits.append((0, allowance(right - left, rate, layout, edge=i in (0, count - 1))))
        loss = 2 * count + i
        # Surplus time on one cue cannot offset a shortfall on another.
        for size in (2, 3):
            first = i + 1 - size
            if first >= 0:
                limit = (right - path[first][0]) * rate // 20
                require(limit, *((j, 1) for j in range(loss + 1 - size, loss + 1)))
        s, e = 2 * i, 2 * i + 1
        require(-(right - left) * rate, (s, 1), (e, -1), (loss, -1))
        require(-floor, (s, 1), (e, -1))
        require(layout.max_ms, (e, 1), (s, -1))
        if i:
            require(0, (s - 1, 1), (s, -1))

    if not count or all(lo == hi for lo, hi in bounds):
        return path
    bounds.extend(deficits)
    weights.extend([2.0] * count)
    # Only a constant number of terms per cue, even for very long chunks.
    matrix = csr_matrix((values, indices, offsets), shape=(len(rhs), len(bounds)))
    solution = linprog(
        weights,
        A_ub=matrix,
        b_ub=rhs,
        bounds=bounds,
        method="highs",
        options={"dual_feasibility_tolerance": 1e-9},
    )
    if not solution.success:
        raise RuntimeError(f"Cannot fit subtitle timings: {solution.message}")
    ms = np.rint(solution.x).astype(np.int64)
    if (
        np.max(abs(solution.x - ms)) >= 1e-5
        or np.any(matrix @ ms > rhs)
        or any(not lo <= x <= hi for x, (lo, hi) in zip(ms, bounds, strict=True))
    ):
        raise RuntimeError("No valid millisecond schedule for subtitles")

    result = []
    for i, (left, right, start, end, wrap) in enumerate(path):
        a, b = map(int, ms[2 * i : 2 * i + 2])
        if any(_coverage(a, b, x, y) < _coverage(start, end, x, y) for x, y in spans[i]):
            raise RuntimeError("Subtitle timing lost aligned speech")
        result.append((left, right, a, b, wrap))
    return result
