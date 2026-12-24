"""Integer timing search over ordered paths of one to three screens."""

from itertools import accumulate

import numpy as np
from numba import njit, types
from numba.typed import List

from ...subtitle_spec import MAX_CUE_MS, MIN_CUE_MS

INF = 1 << 57
# Cost, end, short flag, predecessor, route and three pairs of display times.
FIELDS = 11
MAX_EXITS = 5**3


@njit(cache=True)
def _times(edge, prior, brief, limit, duration, maximum, options):
    """Propose at most five clocks, in preference order for exact ties."""
    cost, minimum, onset, offset, future, speaker, extra, extra_end = edge
    if minimum > maximum or minimum > duration - prior:
        return 0
    goal = min(maximum, max(1000, minimum))
    head = max(0, onset - 120)
    tail = min(duration, offset + 240)
    if future >= offset:
        tail = min(tail, max(future - 120, offset))
    start = max(prior, min(head, duration - goal))
    n = 0
    if prior + minimum <= limit and max(start + goal, tail) > limit:
        a = min(start, limit - minimum)
        options[n, 0] = a
        options[n, 1] = min(limit, a + maximum, max(a + minimum, offset))
        n += 1
    options[n, 0] = start
    options[n, 1] = min(duration, start + maximum, max(start + goal, tail))
    options[n + 1, 0] = max(start, min(onset, duration - minimum))
    options[n + 1, 1] = min(duration, start + maximum, max(start + minimum, offset))
    n += 2
    if extra:
        a = max(prior, min(head, offset - goal))
        options[n, 0] = a
        options[n, 1] = min(duration, a + maximum, max(a + goal, offset))
        n += 1
        if extra_end:
            stop = min(offset + 240, future)
            options[n, 0] = max(prior, min(head, stop - goal))
            options[n, 1] = min(stop, duration)
            n += 1
    for i in range(n):
        a, b = options[i, 0], options[i, 1]
        span = b - a
        if span < minimum or span > maximum or b > duration:
            options[i, 1] = -1
            continue
        options[i, 2] = (
            cost
            + 4200 * max(0, speaker - a - 650)
            + 7000 * max(0, a - onset)
            + 5000 * max(0, offset - b)
            + 1200 * max(0, onset - a - 120)
            + 800 * max(0, b - offset - 300)
            + 250 * abs(span - max(goal, offset - onset + 240))
            + 1400 * max(0, 850 - span)
            + 450 * max(0, span - 6000)
            + (50_000_000 if brief and span < 1000 else 0)
        )
    return n


@njit(cache=True)
def _walk(
    edges, limits, duration, maximum, route, rid, entries, exits, count, scratch, slots, options
):
    """Merge identical (end, brief) states in first-encounter order."""
    work = 0
    previous = entries
    n = len(entries)
    for step in range(len(route)):
        sid = route[step]
        last = step + 1 == len(route)
        output = exits if last else scratch[step]
        filled = count if last else 0
        for i in range(n):
            prior = previous[i]
            num = _times(edges[sid], prior[1], prior[2], limits[sid], duration, maximum, options)
            work += num
            for k in range(num):
                a, b = options[k, 0], options[k, 1]
                if b < 0:
                    continue
                brief = int(b - a < 1000)
                key = 2 * b + brief
                idx = slots[int(last), key]
                price = prior[0] + options[k, 2]
                if idx < 0:
                    idx = filled
                    filled += 1
                    slots[int(last), key] = idx
                elif price >= output[idx, 0]:
                    continue
                output[idx, 0] = price
                output[idx, 1] = b
                output[idx, 2] = brief
                if step == 0:
                    output[idx, 3] = i
                    output[idx, 4] = rid
                else:
                    for j in range(3, 5 + 2 * step):
                        output[idx, j] = prior[j]
                output[idx, 5 + 2 * step] = a
                output[idx, 6 + 2 * step] = b
        if not last:
            for j in range(filled):
                slots[0, 2 * output[j, 1] + output[j, 2]] = -1
        previous = output
        n = filled
    return n, work


@njit(cache=True)
def _clear(states, slots, n):
    for i in range(n):
        slots[1, 2 * states[i, 1] + states[i, 2]] = -1


@njit(cache=True)
def _tails(
    edges,
    limits,
    duration,
    maximum,
    paths,
    bounds,
    starts,
    offsets,
    ends,
    lower,
    earliest,
    latest,
    pages,
    memo,
    frames,
    children,
    scratch,
    options,
    position,
    end,
    short,
    bound,
    counts,
):
    """Exact memoized continuation search. Frames replace recursive calls.

    A caller's bound applies only on entry. Frame columns are position, clock,
    brief, memo key, route cursor, best cost, child cursor, count and target.
    """
    depth = 0
    final = len(lower) - 1
    enter = True
    returning = False
    value = INF
    while True:
        if enter and not returning:
            if position == final:
                value = 0
            elif end > latest[position] or lower[position] > bound:
                value = INF
            else:
                # Nearby timings tend to differ by multiples of 50ms. Group them
                # into pages, allocating values only for reachable clocks.
                slot = max(end, earliest[position]) * 2 + short
                page = slot // 6400 * 100 + slot % 100
                number = pages[position, page]
                if not number:
                    number = pages[final, 0] + 1
                    pages[final, 0] = number
                    pages[position, page] = number
                    if (number - 1) % 1024 == 0:
                        memo.append(np.full(65536, -INF, dtype=np.int64))
                key = (number - 1) * 64 + (slot // 100) % 64
                value = memo[key // 65536][key % 65536]
                if value == -INF:
                    frame = frames[depth]
                    frame[0] = position
                    frame[1] = end
                    frame[2] = short
                    frame[3] = key
                    frame[4] = offsets[position]
                    frame[5] = INF
                    frame[6] = frame[7] = 0
                    depth += 1
                    enter = False
                    continue
        returning = False
        if depth == 0:
            return value
        frame = frames[depth - 1]
        kids = children[depth - 1]
        if enter and value < INF:
            frame[5] = min(frame[5], value + kids[frame[6] - 1, 0])
        enter = False
        best = frame[5]
        if frame[6] < frame[7]:
            i = frame[6]
            position = frame[8]
            if kids[i, 0] + lower[position] < best:
                end = kids[i, 1]
                short = kids[i, 2]
                bound = min(INF - 1, best) - kids[i, 0]
                frame[6] += 1
                enter = True
                continue
        pos = frame[0]
        index = frame[4]
        if index >= offsets[pos + 1] or bounds[starts[index]] >= best:
            memo[frame[3] // 65536][frame[3] % 65536] = best
            if best < INF:
                counts[3] += 1
            value = best
            depth -= 1
            returning = True
            enter = True
            continue
        # A suffix needs only the final time and the short-screen flag.
        rid = starts[index]
        frame[4] += 1
        frame[8] = ends[rid]
        scratch[0, 0, 0] = 0
        scratch[0, 0, 1] = frame[1]
        scratch[0, 0, 2] = frame[2]
        n = 1
        for step in range(3):
            sid = paths[rid, step]
            if sid < 0:
                break
            filled = 0
            for j in range(n):
                row = scratch[step, j]
                num = _times(edges[sid], row[1], row[2], limits[sid], duration, maximum, options)
                counts[2] += num
                for k in range(num):
                    b = options[k, 1]
                    if b < 0:
                        continue
                    brief = int(b - options[k, 0] < 1000)
                    price = row[0] + options[k, 2]
                    idx = 0
                    while idx < filled and (kids[idx, 1] != b or kids[idx, 2] != brief):
                        idx += 1
                    if idx == filled:
                        filled += 1
                    elif price >= kids[idx, 0]:
                        continue
                    kids[idx, 0] = price
                    kids[idx, 1] = b
                    kids[idx, 2] = brief
            n = filled
            if step < 2 and paths[rid, step + 1] >= 0:
                for j in range(n):
                    for m in range(3):
                        scratch[step + 1, j, m] = kids[j, m]
        # Sort a small set of exits by price, end and brief flag.
        for i in range(1, n):
            j = i
            while j and (kids[j, 0], kids[j, 1], kids[j, 2]) < (
                kids[j - 1, 0],
                kids[j - 1, 1],
                kids[j - 1, 2],
            ):
                for m in range(3):
                    kids[j, m], kids[j - 1, m] = kids[j - 1, m], kids[j, m]
                j -= 1
        frame[6] = 0
        frame[7] = n


def _ints(seq):
    return np.ascontiguousarray(seq, dtype=np.int64)


class Plan:
    state_limit = 2_000_000

    def __init__(
        self,
        ms,
        rows,
        times,
        flags,
        prices,
        gaps,
        initial,
        bundles,
        *,
        rate,
        width,
        min_ms=MIN_CUE_MS,
        max_ms=MAX_CUE_MS,
    ):
        self.duration = ms = int(ms)
        self.width = width
        self.max_ms = max_ms
        self.size = n = len(times) - 1
        if (
            rate <= 0
            or width <= 0
            or not 0 < min_ms <= max_ms
            or rate * width >= 2**31
            or n < 1
            or not 0 <= ms < (2**31 - 1) // 2
            or any(len(a) != n + 1 for a in (flags, prices, gaps))
            or any(not 0 <= t <= ms for t in times)
        ):
            raise ValueError("Invalid display graph or missing display profile")
        self.screens = []
        self.candidates = [[] for _ in times]
        self.active = [False] * len(rows)
        sums = list(accumulate(prices))
        edges = []
        for sid, raw in enumerate(rows):
            price, left, r, b, a, z = map(int, raw)
            if (
                not 0 <= left < r <= n
                or (b and not left < b < r)
                or (r - left) * 3 * rate >= 2**31
                or not 0 <= a <= ms
                or not 0 <= z <= ms
            ):
                raise ValueError("Invalid screen bounds")
            cost = int(price + sums[r - 1] - sums[left] - prices[b] + gaps[b])
            self.screens.append((cost, left, r, b, a, z))
            if z - a <= max(30000, max_ms):
                self.candidates[left].append(sid)
            minimum = max(min_ms, (r - left) * rate)
            extra = (flags[left] | flags[r]) & 1 or (minimum < 1000 and z - a < 1000)
            edges.append(
                (
                    cost,
                    minimum,
                    a,
                    z,
                    times[r],
                    times[b] if flags[b] & 2 else 0,
                    int(extra),
                    flags[r] & 1,
                )
            )
        self.edges = _ints(edges).reshape(-1, 8)
        self.limits = np.full(len(rows), -1, dtype=np.int64)
        self.registered = set()
        self.routes = []
        starts = [[] for _ in times]
        self.ending = [[] for _ in times]
        positions = []
        self.earliest = np.full(n + 1, ms, dtype=np.int64)
        for sid in initial:
            if sid < 0:
                raise IndexError(sid)
            self.active[sid] = True
            self.routes.append((sid,))
        for group in bundles:
            route = self._chain(group)
            self.registered.add(route)
            self.routes.append(route)
        for rid, route in enumerate(self.routes):
            _, left, r, _, a, z = self.screens[route[0]]
            end = self.screens[route[-1]][2]
            starts[left].append(rid)
            self.ending[end].append(rid)
            positions.append(end)
            target = min(max_ms, max(1000, edges[route[0]][1]))
            head = min(a - 120, ms - target, z - target, times[r] - target)
            self.earliest[left] = min(self.earliest[left], max(0, head))
        self.paths = _ints([route + (-1,) * (3 - len(route)) for route in self.routes]).reshape(
            -1, 3
        )
        self.ends = _ints(positions)
        lower = [INF] * (n + 1)
        latest = [-1] * (n + 1)
        lower[n], latest[n] = 0, ms
        bounds = [0] * len(self.routes)
        for pos in reversed(range(n)):
            for rid in starts[pos]:
                value = lower[positions[rid]]
                limit = latest[positions[rid]]
                for sid in self.routes[rid]:
                    cost, minimum, a, z = edges[sid][:4]
                    value += cost + 5000 * max(0, z - a - max_ms)
                    limit -= minimum
                bounds[rid] = value
                lower[pos] = min(lower[pos], value)
                latest[pos] = max(latest[pos], limit)
            starts[pos].sort(key=lambda i: (bounds[i], i))
        self.lower = _ints(lower)
        self.latest = _ints(latest)
        self.bounds = _ints(bounds)
        self.starts = _ints([i for ids in starts for i in ids])
        self.offsets = _ints(list(accumulate(map(len, starts), initial=0)))
        self.prefixes = [np.empty((0, FIELDS), dtype=np.int64) for _ in times]
        self.counts = np.zeros(5, dtype=np.int64)
        self.options = np.empty((5, 3), dtype=np.int64)
        self.slots = np.full((2, 2 * (ms + 1)), -1, dtype=np.int32)
        self.scratch = np.empty((2, 128, FIELDS), dtype=np.int64)
        self.exits = np.empty((128, FIELDS), dtype=np.int64)
        self.frames = np.empty((n, 9), dtype=np.int64)
        self.children = np.empty((n, MAX_EXITS, 3), dtype=np.int64)
        self.tail_scratch = np.empty((3, 25, 3), dtype=np.int64)
        self.pages = np.zeros((n + 1, (ms // 3200 + 1) * 100), dtype=np.int32)
        self.memo = List.empty_list(types.int64[::1])

    def _chain(self, indices):
        route = tuple(map(int, indices))
        if not 1 <= len(route) <= 3:
            raise ValueError("Expected one to three screens")
        last = None
        for sid in route:
            if sid < 0:
                raise IndexError(sid)
            _, left, r, *_ = self.screens[sid]
            if last is not None and last != left:
                raise ValueError("Disconnected screen route")
            last = r
        return route

    def register(self, indices):
        self.registered.add(self._chain(indices))

    def _advance(self, route, rid, entries, used, which):
        n = len(entries)
        if not n:
            return used
        cap = self.slots.shape[1]
        required = min(cap, n * 5 ** (len(route) - 1))
        if len(route) > 1 and self.scratch.shape[1] < required:
            self.scratch = np.empty((2, required, FIELDS), dtype=np.int64)
        required = min(cap, used + n * 5 ** len(route))
        if len(self.exits) < required:
            out = np.empty((min(cap, max(2 * len(self.exits), required)), FIELDS), dtype=np.int64)
            out[:used] = self.exits[:used]
            self.exits = out
        filled, work = _walk(
            self.edges,
            self.limits,
            self.duration,
            self.max_ms,
            route,
            rid,
            entries,
            self.exits,
            used,
            self.scratch,
            self.slots,
            self.options,
        )
        self.counts[which] += work
        return filled

    def solve(self, beam, bound):
        if beam < 0:
            raise ValueError("Negative beam size")
        self.prefixes[0] = np.zeros((1, FIELDS), dtype=np.int64)
        self.counts[0] = self.counts[4] = 0
        for pos in range(1, self.size + 1):
            n = 0
            for rid in self.ending[pos]:
                route = self.routes[rid]
                entries = self.prefixes[self.screens[route[0]][1]]
                n = self._advance(route, rid, entries, n, 0)
            _clear(self.exits, self.slots, n)
            states = self.exits[:n]
            if not n:
                self.prefixes[pos] = states.copy()
                continue
            order = np.lexsort((states[:, 2], states[:, 1], states[:, 0]))
            states = states[order]
            if beam and n > beam:
                early = states[:, 1].argmin()
                k = beam
                if early >= beam:
                    states[k] = states[early]
                    k += 1
                states = states[:k].copy()
            elif not beam:
                states = states[states[:, 0] <= bound - self.lower[pos]]
                late = states[:, 1] > self.earliest[pos]
                for brief in (0, 1):
                    indices = np.flatnonzero(~late & (states[:, 2] == brief))
                    if len(indices):
                        late[indices[0]] = True
                states = states[late]
            self.prefixes[pos] = states
            self.counts[4] += len(states)
            if self.counts[4] > self.state_limit:
                raise RuntimeError("Screen search exceeded its state limit")
        if not len(self.prefixes[-1]):
            return INF, []
        result = []
        pos, i = self.size, 0
        while pos:
            row = self.prefixes[pos][i]
            i, rid = map(int, row[3:5])
            route = self.routes[rid]
            for j in reversed(range(len(route))):
                result.append([int(route[j]), int(row[5 + 2 * j]), int(row[6 + 2 * j]), rid])
            pos = self.screens[route[0]][1]
        result.reverse()
        return int(self.prefixes[-1][0, 0]), result

    def score(self, indices):
        route = self._chain(indices)
        entries = self.prefixes[self.screens[route[0]][1]]
        n = self._advance(route, -1, entries, 0, 1)
        _clear(self.exits, self.slots, n)
        right = self.screens[route[-1]][2]
        result = [INF]
        for row in self.exits[:n]:
            cost = int(row[0])
            if cost + self.lower[right] >= result[0]:
                continue
            remaining = int(
                _tails(
                    self.edges,
                    self.limits,
                    self.duration,
                    self.max_ms,
                    self.paths,
                    self.bounds,
                    self.starts,
                    self.offsets,
                    self.ends,
                    self.lower,
                    self.earliest,
                    self.latest,
                    self.pages,
                    self.memo,
                    self.frames,
                    self.children,
                    self.tail_scratch,
                    self.options,
                    right,
                    int(row[1]),
                    int(row[2]),
                    result[0] - cost,
                    self.counts,
                )
            )
            if remaining == INF or cost + remaining >= result[0]:
                continue
            start = entries[row[3]]
            result = [
                cost + remaining,
                int(start[0]),
                cost - int(start[0]),
                remaining,
                int(start[1]),
                int(start[2]),
                int(row[1]),
                int(row[2]),
                *row[5 : 5 + 2 * len(route)].tolist(),
            ]
        return result

    def counters(self):
        return self.counts.tolist()


class ReservePlan(Plan):
    state_limit = 500_000

    def reserve_tail(self, limits):
        if len(limits) != self.size + 1 or limits[-1] != self.duration or limits[0] < 0:
            raise ValueError("Invalid reserved schedule")
        for i, (_, left, right, *_) in enumerate(self.screens):
            self.limits[i] = limits[right]
            self.earliest[left] = min(self.earliest[left], max(0, limits[right] - self.edges[i, 1]))
