"""Clock proposals and lower bounds for global screen search."""

import numpy as np
from numba import njit

from .clocks import INF, _times
from .screen_evidence import PRIORITY

LATE = 12000
SLOPES = 8


@njit(cache=True)
def _target(read, maximum):
    # Aim for an extra quarter reading time when space permits.
    return min(maximum, max(1000, (read * 5 + 3) // 4))


@njit(cache=True)
def _lost_voice(voice, offsets, rate, left, right, a, b):
    price = 0
    for p in range(left, right):
        total, covered = 0, 0
        for k in range(offsets[p], offsets[p + 1]):
            start, end = voice[k]
            total += end - start
            covered += max(0, min(end, b) - max(start, a))
        if total:
            price += 7000 * rate * (total - covered) // total
    return price


@njit(cache=True)
def clocks(
    edge, prior, brief, limit, duration, maximum, opt, meta, left, right, voice, offsets, rate
):
    """Include onset/offset, reading, next-voice and remaining-space alternatives."""
    first_count = _times(edge, prior, brief, limit, duration, maximum, opt)
    price, minimum, onset, offset, future, turn, _, _ = edge
    read, on_screen, past, natural, reserved = meta
    if prior + minimum > duration or minimum > maximum:
        return 0
    target = _target(read, maximum)
    first = max(prior, min(max(0, onset - 120), duration - target))
    last = min(duration, first + maximum, max(first + target, offset))
    count = first_count
    opt[count, 0], opt[count, 1] = first, last
    opt[count + 1, 0] = max(prior, min(first, last - target))
    opt[count + 1, 1] = min(duration, offset + 240, future)
    opt[count + 2, 0] = max(prior, min(first, offset - target))
    opt[count + 2, 1] = min(duration, max(offset, opt[count + 2, 0] + target))
    count += 3
    for stop in (natural, reserved):
        for length in (minimum, target):
            start = max(prior, min(max(0, onset - 120), stop - length))
            if start + minimum <= stop <= start + maximum:
                opt[count, 0], opt[count, 1] = start, stop
                count += 1
    kept = 0
    for k in range(count):
        a, b = opt[k, 0], opt[k, 1]
        span = b - a
        if a < prior or b > duration or span < minimum or span > maximum:
            continue
        duplicate = False
        for j in range(kept):
            if opt[j, 0] == a and opt[j, 1] == b:
                duplicate = True
                break
        if duplicate:
            continue
        late = max(0, a - onset)
        early = max(0, offset - b)
        cost = (
            price
            + 11200 * max(0, turn - a - 650)
            + 4200 * max(0, on_screen - a - 650)
            + LATE * late
            + 10000 * early
            + 1200 * max(0, onset - a - 120)
            + 800 * max(0, b - offset - 300)
            + 250 * abs(span - max(min(maximum, max(1000, minimum)), offset - onset + 240))
            + 450 * max(0, span - 6000)
            + 1400 * max(0, target - span)
            + 1400 * max(0, 850 - span)
            + (800 + 5 * min(1000, read)) * max(0, 1000 - span)
            + (PRIORITY if brief and span < 1000 else 0)
        )
        if past >= 0:
            cost += 5000 * max(0, b - past - 650)
        if late or early:
            cost += _lost_voice(voice, offsets, rate, left, right, a, b)
        opt[kept, 0], opt[kept, 1], opt[kept, 2] = a, b, cost
        kept += 1
    return kept


@njit(cache=True)
def _floor(edge, meta, start, finish, stop, maximum):
    """Optimistic clock price when a>=start, finish<=b<=stop."""
    _, need, onset, offset, _, turn, _, _ = edge
    read, inside, past = meta[:3]
    late = max(0, max(start, finish - maximum) - onset)
    early = max(0, offset - stop)
    width = min(maximum, stop - start)
    first_end = max(start + need, finish)
    goal = max(min(maximum, max(1000, need)), offset - onset + 240)
    return (
        10000 * max(late + early, offset - onset - width)
        + (LATE - 10000) * late
        + 1200 * max(0, onset - (stop - need) - 120)
        + 800 * max(0, first_end - offset - 300)
        + 11200 * max(0, turn - (stop - need) - 650)
        + 4200 * max(0, inside - (stop - need) - 650)
        + 1400 * max(0, _target(read, maximum) - width)
        + 1400 * max(0, 850 - width)
        + (800 + 5 * min(1000, read)) * max(0, 1000 - width)
        + 250 * max(0, goal - width)
        + 450 * max(0, need - 6000)
        + (5000 * max(0, first_end - past - 650) if past >= 0 else 0)
    )


@njit(cache=True)
def _grid(k, a, b, edges, meta, maximum, first, reserve, step, grid, voice, offsets, rate):
    """Bound suffixes more tightly when the reading budget is almost exhausted.

    The cells are only for pruning. Transitions retain millisecond precision.
    """
    price, need, onset, offset = edges[k, :4]
    for i in range(grid.shape[1]):
        start = first[a] + i * step[a]
        if start + need > reserve[b]:
            break
        best = grid[a, i]
        for j in range(max(0, (start + need - first[b]) // step[b]), grid.shape[1]):
            finish = first[b] + j * step[b]
            stop = min(reserve[b], finish + step[b] - 1)
            if stop < finish:
                break
            cost = price + grid[b, j]
            if cost >= best:
                continue
            cost += _floor(edges[k], meta[k], start, finish, stop, maximum)
            if cost < best and (start > onset or stop < offset):
                cost += _lost_voice(voice, offsets, rate, a, b, start, stop)
            best = min(best, cost)
        grid[a, i] = best


@njit(cache=True)
def clock_bounds(edges, left, ends, meta, reserve, duration, maximum, voice, offsets, rate):
    """Bound remaining price and identify equivalent early arrival states.

    The earliest feasible prefix and latest finish of each screen enclose
    every legal clock. Lower bounds may combine independently best terms.
    Later arrivals incur at least LATE per ms beyond the next onset.
    """
    n = len(reserve) - 1
    first = np.full(n + 1, duration + 1, np.int64)
    first[0] = 0
    for b in range(1, n + 1):
        for k in range(ends[b], ends[b + 1]):
            if edges[k, 1] <= maximum:
                a = left[k]
                first[b] = min(first[b], first[a] + edges[k, 1])
    bins = 8 if duration - n * rate <= 2000 else 0
    grid = np.full((n + 1, bins), INF, np.int64)
    grid[n, :] = 0
    step = np.maximum(1, (reserve - first + bins) // max(1, bins))
    ready = np.full(n + 1, -1, np.int64)
    ready[n] = duration
    early = np.full(n + 1, duration, np.int64)
    lower = np.full((n + 1, SLOPES + 1), INF, np.int64)
    for i in range(SLOPES + 1):
        lower[n, i] = -i * LATE * duration
    optimistic = np.full(len(edges), INF, np.int64)
    for b in range(n, 0, -1):
        stop = reserve[b]
        for k in range(ends[b], ends[b + 1]):
            cost, need, onset, offset, future, turn, _, _ = edges[k]
            a = left[k]
            start = first[a]
            read = meta[k, 0]
            goal = min(maximum, max(1000, need))
            target = _target(read, maximum)
            meta[k, 3], meta[k, 4] = -1, -1
            head = min(
                onset - 120,
                duration - goal,
                offset - goal,
                future - goal,
                offset - target,
                stop - need,
            )
            if need <= maximum and stop >= need:
                natural = min(duration, max(0, future))
                soft = min(stop, max(natural - 650, min(ready[b], natural)))
                ready[a] = max(ready[a], soft - need)
                meta[k, 3], meta[k, 4] = natural, soft
                head = min(head, natural - max(need, target), soft - max(need, target))
            early[a] = min(early[a], max(0, head))
            width = min(maximum, stop - start)
            if need > width:
                continue
            bound = _floor(edges[k], meta[k], start, 0, stop, maximum)
            if start > onset or stop < offset:
                bound += _lost_voice(voice, offsets, rate, a, b, start, stop)
            if bins:
                _grid(
                    k, a, b, edges, meta, maximum, first, reserve, step, grid, voice, offsets, rate
                )
            optimistic[k] = bound
            lower[a, 0] = min(lower[a, 0], cost + bound + lower[b, 0])
            # For arrival t each suffix costs >= lower[a,i] + i*LATE*t.
            # Propagate either the static or the delay bound, never both.
            for i in range(1, SLOPES + 1):
                static = bound + lower[b, i] + i * LATE * need
                delay = -LATE * onset + lower[b, i - 1] + (i - 1) * LATE * need
                lower[a, i] = min(lower[a, i], cost + max(static, delay))
    return optimistic, early, lower, first, step, grid
