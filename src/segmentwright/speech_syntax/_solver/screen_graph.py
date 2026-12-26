"""Form the legal screen DAG and minimize over internal line breaks."""

import numpy as np
from numba import njit

from . import capacity
from .clocks import INF
from .screen_evidence import BOND, INSIDE, PRIORITY, speaker_pairs, speech_boundaries
from .speaker_cost import TURN

# Each edge stores one compressed screen, regardless of how many newlines fit.
MAX_EDGES = 2_000_000


@njit(cache=True)
def _lines(points, width, flags, visible, surface, terms, cuts):
    """Store each legal line once, by end and distance in point indices."""
    line = np.full((len(points), width + 1), INF, np.int64)
    for j in range(1, len(points)):
        right = points[j]
        for i in range(j - 1, -1, -1):
            left = points[i]
            if right - left > width:
                break
            if visible[right] != visible[left]:
                units = surface[right] - surface[left]  # Half-width columns
                price = terms[right] + 350000 + 625 * (units - 22) ** 2 + 55000 * max(0, 8 - units)
                if not flags[right] & 2:
                    if cuts[right] >= 2:
                        price += BOND
                    if right - left == 1 and not flags[left] & 2:
                        price += 850000
                line[j, j - i] = price
            if flags[left]:
                break
    return line


@njit(cache=True)
def _groups(points, width, height, limit, flags, line):
    """Group line shapes by source extent. A marked exchange has one shape."""
    groups = np.empty((min(len(points) * limit, MAX_EDGES), 3), np.int64)
    size = 0
    for j in range(1, len(points)):
        turn = 0
        for i in range(j - 1, -1, -1):
            left, right = points[i], points[j]
            if right - left > limit:
                break
            if i + 1 < j and flags[points[i + 1]] & 2:
                if turn or height == 1:
                    break
                turn = i + 1
            fits = right - left <= width and line[j, j - i] != INF
            if turn:
                mid = points[turn]
                fits = (
                    max(mid - left, right - mid) <= width - 2
                    and line[turn, turn - i] != INF
                    and line[j, j - turn] != INF
                )
            elif not fits and height == 2:
                for k in range(max(i + 1, j - width), min(j, i + width + 1)):
                    if line[k, k - i] != INF and line[j, j - k] != INF:
                        fits = True
                        break
            if fits:
                if size >= MAX_EDGES:
                    raise capacity.DisplayCapacityError(
                        "Too many screen candidates. Use narrower lines or shorter timed chunks."
                    )
                groups[size, 0] = i
                groups[size, 1] = j
                groups[size, 2] = turn
                size += 1
    return groups[:size].copy()


def _schedule(groups, points, x, layout):
    spans = [(int(a), int(b)) for a, b in points[groups[:, :2]]]

    def schedule(rate):
        return np.asarray(
            capacity.tail_schedule(
                x.D,
                x.N,
                spans,
                rate,
                min_ms=layout.min_ms,
                max_ms=layout.max_ms,
                strict_cps=layout.strict_cps,
            ),
            dtype=np.int64,
        )

    try:
        return layout.ms_per_char, schedule(layout.ms_per_char)
    except capacity.ReadingTimeShortfall as exc:
        return exc.ms_per_char, schedule(exc.ms_per_char)


@njit(cache=True)
def _spans(points, groups, rate, floor, raw, support, flags, pauses, charges, starts, past):
    """Price the terms that are independent of the break and acoustic path."""
    edges = np.zeros((len(groups), 8), np.int64)
    ends = np.zeros(len(flags) + 1, np.int64)
    left = np.empty(len(groups), np.int64)
    timing = np.empty((len(groups), 5), np.int64)
    for index in range(len(groups)):
        i, j, turn = groups[index]
        a, b = points[i], points[j]
        left[index] = a
        ends[b + 1] += 1
        onset, offset = INF, -INF
        for p in range(a, b):
            if support[p, 2]:
                onset = min(onset, support[p, 0])
                offset = max(offset, support[p, 1])
        if onset == INF:
            onset, offset = raw[a, 0], raw[b - 1, 1]
        price = 480000 + 5000 * max(0, offset - onset - 6700)
        for p in range(a + 1, b):
            if flags[p] & 2:
                continue
            gap, hard, suspect = pauses[p]
            if hard or suspect or gap >= 350:
                price += 450 * max(0, support[p, 0] - onset - 1600) + 500 * min(4500, gap)
                price += hard * TURN + suspect * INSIDE
        for lo, hi, fee in charges:
            if a < lo and b > hi:
                price += fee
        edges[index, 0] = price
        edges[index, 1] = max(floor, (b - a) * rate)
        edges[index, 2] = onset
        edges[index, 3] = offset
        edges[index, 4] = support[b, 0]
        # All spans offer both end-anchored clocks.
        edges[index, 6] = edges[index, 7] = 1
        timing[index, 0] = (b - a) * rate
        timing[index, 1] = np.max(starts[a:b])
        timing[index, 2] = -1
        if turn:
            edges[index, 5] = support[points[turn], 0]
            timing[index, 2] = past[points[turn]]
    return edges, left, np.cumsum(ends), timing


@njit(cache=True)
def _compress(points, line, groups, edges, height, support, pauses, switch, fees, pins, gaps):
    """Price every shape before pruning. Ties prefer layout cost then leftmost break."""
    width = line.shape[1] - 1
    breaks = np.zeros(len(groups), np.int64)
    sums = np.cumsum(pins)
    for index in range(len(groups)):
        i, j, turn = groups[index]
        left, right = points[i], points[j]
        mixed = switch[right] > left
        best = base = INF
        mid = 0
        if right - left <= width and line[j, j - i] != INF:
            best = base = line[j, j - i]
            if mixed:
                best += INSIDE + PRIORITY
        if height == 2:
            for k in range(
                turn if turn else max(i + 1, j - width), turn + 1 if turn else min(j, i + width + 1)
            ):
                if line[k, k - i] == INF or line[j, j - k] == INF:
                    continue
                p = points[k]
                lead = support[p, 0] - edges[index, 2]
                shape = (
                    line[k, k - i] + line[j, j - k] + 60000 + 150000 * int(2 * p - left - right > 8)
                )
                shape += 1800 * max(0, lead - 200) if turn else 450 * max(0, lead - 1600)
                price = shape + fees[p] - pins[p] + gaps[p]
                if not turn and pauses[p, 2]:
                    price -= INSIDE
                if mixed:
                    if switch[p] > left or switch[right] > p:
                        price += INSIDE + PRIORITY
                    elif not turn:
                        price += PRIORITY
                if (price, shape, p) < (best, base, mid):
                    best, base, mid = price, shape, p
        assert best < INF
        breaks[index] = mid
        edges[index, 0] += best + fees[right] + sums[right - 1] - sums[left] + TURN * int(mixed)
    return breaks


def screens(x, words, layout, costs):
    """Yield a price-minimized screen graph for each acoustic segmentation."""
    width, height = layout.standard, layout.max_lines
    limit = width * height
    if layout.strict_cps:
        limit = min(limit, layout.max_ms // layout.ms_per_char)
        if not limit:
            raise capacity.DisplayCapacityError(
                "Strict reading budget cannot display one character"
            )
    points = x.legal | x.turns | {0, x.N}
    extra = capacity.fallback(x.text, sorted(points), min(width, limit), x.scores)
    points = np.asarray(sorted(points | extra), dtype=np.int64)
    flags = np.zeros(x.N + 1, dtype=np.int64)
    flags[list(x.split21)] = 1
    flags[list(x.turns)] = 2
    visible = np.asarray([0] + [int(not c.isspace()) for c in x.text], dtype=np.int64).cumsum()
    surface = np.asarray(x.surface) * 2
    if not np.all(surface == np.floor(surface)):
        raise ValueError("Expected half-width display units")
    terms = np.asarray([0] + [x.term[i] for i in range(1, x.N + 1)], dtype=np.int64)
    cuts = np.zeros_like(flags)
    for p in points[1:-1]:
        cuts[p] = 3 if p in extra else x.cut(p)
    line = _lines(points, width, flags, visible, surface.astype(np.int64), terms, cuts)
    groups = _groups(points, width, height, limit, flags, line)
    rate, reserve = _schedule(groups, points, x, layout)
    pauses = np.zeros((x.N + 1, 3), dtype=np.int64)
    pauses[1:-1, 0] = [x.Z[i]["q"] for i in range(1, x.N)]
    pauses[list(x.hard), 1] = 1
    pauses[list(x.suspect), 2] = 1
    raw = np.asarray(x.T, dtype=np.int64)
    support = np.empty((x.N + 1, 3), dtype=np.int64)
    for p, spans in enumerate(x.voice):
        if spans:
            support[p] = (spans[0][0], spans[-1][1], 1)
        else:
            support[p] = (*x.defend.get(p, x.T[p]), int(p in x.defend))
    support[x.N] = (x.D, x.D, 0)
    past = np.full_like(flags, -1)
    for p in x.turns:
        for j in range(p - 1, -1, -1):
            if x.voice[j]:
                past[p] = x.voice[j][-1][1]
                break
            if flags[j]:
                break
    fees, starts = speech_boundaries(x, words)
    switch = speaker_pairs(x)
    charges = np.asarray(costs, dtype=np.int64).reshape(-1, 3)
    base, left, ends, timing = _spans(
        points, groups, rate, layout.min_ms, raw, support, flags, pauses, charges, starts, past
    )
    for loss, anchors in x.alternatives["paths"]:
        pins = np.zeros_like(flags)
        gaps = np.zeros_like(flags)
        for p in anchors:
            pins[p] = TURN if p in x.ls[-1] else TURN // 2
            if x.Z[p]["g"] >= 650:
                gaps[p] = TURN // 2
        edges = base.copy()
        breaks = _compress(
            points, line, groups, edges, height, support, pauses, switch, fees, pins, gaps
        )
        yield rate, loss, edges, left, ends, timing, reserve, breaks
