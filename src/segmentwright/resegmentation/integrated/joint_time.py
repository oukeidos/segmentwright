"""Refine connected caption times on a sparse grid, without changing the layout."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class _Cue:
    chunk: object
    start: int
    end: int
    lo: int
    hi: int
    minimum: int
    target: int
    onset: int
    offset: int
    tokens: list
    first: int
    last: int
    restart: bool
    risk: bool


def _evidence(i, j, signal):
    """Clip crossing tokens by character share. Keep timestamps local here."""
    vad = signal["vad"]
    tokens = []
    previous = None
    for lo, hi, x, y, _ in signal["tokens"]:
        if hi <= i:
            previous = y
            continue
        if lo >= j or hi <= lo:
            continue
        a = x + round((y - x) * max(i - lo, 0) / (hi - lo))
        b = y - round((y - x) * max(hi - j, 0) / (hi - lo))
        if b > a:
            voice = any(u < b + 100 and v > a - 100 for u, v in vad)
            tokens.append((a, b, 1.0 if voice else 0.32, lo))

    # A stretched first token or a stray prefix can put the whole caption
    # in the preceding pause. Require a distinct later speech onset.
    for n in range(1, len(tokens)):
        x, _, _, pos = tokens[n]
        a, b, _, _ = tokens[0]
        if pos - i > 4 or x - a < 2400:
            continue
        if b - a < 1800:
            attached = previous is not None and a - previous <= 360
            if x - tokens[n - 1][1] < 2200 or (
                not attached
                and (
                    any(t[2] == 1 for t in tokens[:n])
                    or sum(y - x for x, y, w, _ in tokens[n:] if w == 1 and y - x <= 1600) < 180
                )
            ):
                continue
        starts = [u for u, v in vad if x - 1150 <= u <= x + 180 and v >= x and u - a > 1700]
        if starts:
            return [(min(max(starts), x - 100), x, 0.78, i), *tokens[n:]], True
    return tokens, False


def _missing(s, e, a, b):
    return b - a - max(0, min(e, b) - max(s, a))


def _prepare(row, origin, limit, signal, mix, chunk):
    i, j, _, s, e = row
    duration, onset, offset = (round(float(v) * 1000) for v in mix[:3])
    raw, restart = _evidence(i, j, signal)
    if restart:
        # A token spanning the next caption can be evidence for that caption
        # alone. Do not move a cue across a pause on a shared fragment.
        own = {lo for lo, hi, *_ in signal["tokens"] if i <= lo < hi <= j}
        if not any(pos in own and weight == 1 and b - a <= 1600 for a, b, weight, pos in raw[1:]):
            raw, restart = [], False
    if not restart and len(raw) > 1:
        # An isolated final token after a long pause is not enough to
        # choose between two supported but incompatible speech regions.
        _, before, w0, _ = raw[-2]
        after, _, w1, _ = raw[-1]
        if after - before >= 2400 and w0 == w1 == 1:
            raw = []
    tokens = [(a, b, 0.08 if b - a > 1600 else weight) for a, b, weight, _ in raw]
    reliable = [(a, b) for a, b, w in tokens if w > 0.1]
    first, last = (reliable[0][0], reliable[-1][1]) if reliable else (s, e)
    if restart:
        # F4's old onset is misleading after a restart. Keep a little tail
        # up to the next token, without fabricating extra token coverage.
        onset = first - 160
        edge = next((x for lo, _, x, _, _ in signal["tokens"] if lo >= j), limit)
        last = min(last + 200, max(last, edge))
    miss = sum(w * _missing(s, e, a, b) for a, b, w in tokens)
    risk = any(w >= 0.5 for _, _, w in tokens) and (
        restart or miss >= 180 or first - s > 1250 or e - last > 1500
    )
    # A small isolated suffix within continuous VAD is weak evidence for
    # extending a cue across a long pause (e.g. over unrelated singing).
    for n in range(1, len(tokens)):
        x, y = tokens[n - 1][1], tokens[n][0]
        if (
            y - x >= 2400
            and y > e
            and last - y <= 640
            and any(u <= x and v >= y for u, v in signal["vad"])
        ):
            tokens = tokens[:n] + [(a, b, w * 0.12) for a, b, w in tokens[n:]]
            offset = e
            duration = max(duration, e - first)
            break
    floor = max(500, ((j - i) * 1000 + 13) // 14, min(1000, e - s))
    return _Cue(
        chunk,
        s + origin,
        e + origin,
        origin,
        origin + limit,
        floor,
        duration,
        onset + origin,
        offset + origin,
        [(a + origin, b + origin, w) for a, b, w in tokens],
        first + origin,
        last + origin,
        restart,
        risk,
    )


def _loss(r, s, e):
    # Late appearance is costlier than early removal. Penalize newly
    # uncovered speech even if better coverage elsewhere offsets it.
    loss = 0.0
    for a, b, w in r.tokens:
        late = max(0, min(b, s) - a)
        early = max(0, b - max(a, e))
        extra = max(0, late + early - _missing(r.start, r.end, a, b))
        loss += w * (8.0 * late + 6.5 * early + 4.0 * extra)
    delta = abs(s - r.start) + abs(e - r.end)
    loss += 2.2 * max(0, r.first - s - 320) + 1.1 * max(0, e - r.last - 500)
    loss += 0.6 * min(1800, abs(e - s - r.target)) + 0.45 * max(0, e - s - 6000)
    loss += 0.45 * min(1200, abs(s - r.onset)) + 0.32 * min(1200, abs(e - r.offset))
    return loss + (660 if delta else 0) + 0.28 * min(2500, delta)


def display_loss(signal, prior, index, start, end):
    """Score a rendered cue in chunk-local milliseconds against its own F4 draft."""
    cue = _prepare(prior["draft"][index], 0, signal["limit"], signal, prior["mix"][index], None)
    return round(_loss(cue, start, end))


def _allowance(r):
    # A normal cue can give up at most 10% of its duration on one
    # side, only for a restart, never across a token or a chunk seam.
    return min(160, (r.end - r.start) // 10, r.end - r.start - r.minimum)


def _options(r, left, right, locked):
    a, b = r.start, r.end
    if not r.risk:
        yield a, b, 0
        if locked or not r.tokens:
            return
        room = _allowance(r)
        if left and left.restart and left.chunk == r.chunk and left.last > a:
            cut = min(room, left.last - a, r.tokens[0][0] - a)
            if cut > 0:
                yield a + cut, b, 550 + cut
        if right and right.restart and right.chunk == r.chunk and right.first < b:
            cut = min(room, b - right.first, b - r.tokens[-1][1])
            if cut > 0:
                yield a, b - cut, 550 + cut
        return

    u, v = r.first, r.last
    starts = {a, u, u - 160, u - 320, r.onset, v - r.target, v - r.minimum}
    ends = {b, v, v + 160, v + 500, r.offset, u + r.target, u + r.minimum}
    if left:
        starts.update([left.end, left.last, (left.last + u) // 2])
        if r.restart:
            starts.add(left.end - _allowance(left))
    if right:
        ends.update([right.start, right.first, (v + right.first) // 2])
        if r.restart:
            ends.add(right.start + _allowance(right))
    for s in sorted(starts):
        if not r.lo <= s <= r.hi - r.minimum:
            continue
        for e in sorted(ends | {s + r.minimum, s + r.target}):
            if not s + r.minimum <= e <= r.hi or e - s > max(8000, b - a):
                continue
            yield s, e, _loss(r, s, e)


def _solve(cues, locked):
    # Future costs depend only on the last end and the short-screen bit.
    states = {(None, False): (0, None)}
    for n, r in enumerate(cues):
        left = cues[n - 1] if n else None
        right = cues[n + 1] if n + 1 < len(cues) else None
        new = {}
        for s, e, cost in _options(r, left, right, n in locked):
            short = e - s < 1000
            key = e, short
            for (prev, was_short), (value, node) in states.items():
                if prev is not None and prev > s:
                    continue
                total = value + cost + 550 * (short and was_short)
                if prev is not None and 0 < s - prev < 400:
                    total += 0.32 * (400 - s + prev)
                if key not in new or total < new[key][0]:
                    new[key] = total, ((s, e), node)
        states = new
    _, node = min(states.values(), key=lambda item: item[0])
    path = []
    while node is not None:
        pair, node = node
        path.append(pair)
    return path[::-1]


def _protected(cues):
    path = _solve(cues, set())
    donors = {i for i, r in enumerate(cues) if not r.risk and path[i] != (r.start, r.end)}
    if not donors:
        return path
    # Compare against the feasible path with normal cues frozen. Roll
    # back unnecessary trims and re-solve so adjacent cues cannot overlap.
    fixed = _solve(cues, set(range(len(cues))))
    # Keep only trims that demonstrably buy coverage. Test again after
    # partial rollback since the constrained optimum may move both sides.
    for _ in range(2):
        keep = set()
        for i in donors:
            if path[i] == (cues[i].start, cues[i].end):
                continue
            j = i - 1 if path[i][0] != cues[i].start else i + 1
            gain = sum(
                w * (_missing(*fixed[j], a, b) - _missing(*path[j], a, b))
                for a, b, w in cues[j].tokens
            )
            if gain >= 120:
                keep.add(i)
        if not keep:
            return fixed
        if keep == donors:
            return path
        donors = keep
        path = _solve(cues, set(range(len(cues))) - keep)
    return fixed


def refine(clock, groups, signals):
    """Return new connected rows. Only mix is in seconds, all other times in ms."""
    out = {k: [list(row) for row in rows] for k, rows in clock.items()}
    videos = defaultdict(list)
    for k in out:
        video, origin, limit = groups[k]
        videos[video].append((origin, k, limit))
    for chunks in videos.values():
        rows, cues = [], []
        for origin, k, limit in sorted(chunks, key=lambda x: x[0]):
            signal = signals[k]
            for row, mix in zip(out[k], signal["mix"], strict=True):
                rows.append(row)
                cues.append(_prepare(row, int(origin), int(limit), signal, mix, k))
        if not any(r.risk for r in cues):
            continue
        path = _protected(cues)
        if any(e > s for (_, e), (s, _) in pairwise(path)):
            raise ValueError("refined captions overlap")
        for row, r, (s, e) in zip(rows, cues, path, strict=True):
            if not r.lo <= s <= e - r.minimum or e > r.hi:
                raise ValueError("invalid refined duration")
            row[3:] = [int(s - r.lo), int(e - r.lo)]
    return out
