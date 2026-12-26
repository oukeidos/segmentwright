"""Global display search over source coverage, end time and short-screen state."""

import numpy as np
from numba import njit

from .capacity import DisplayCapacityError
from .clocks import INF
from .screen_clock import LATE, clock_bounds, clocks
from .screen_evidence import voice_intervals
from .screen_graph import screens

STATE_LIMIT = 2_000_000


@njit(cache=True)
def _expand(table, size):
    if size >= STATE_LIMIT:
        raise DisplayCapacityError(
            "Screen search reached the state limit. Split the transcript into shorter timed chunks."
        )
    result = np.empty((min(STATE_LIMIT, len(table) * 2), 6), np.int64)
    result[:size] = table[:size]
    return result


@njit(cache=True)
def _order(rows, size):
    indices = np.argsort(rows[:size, 0])
    # Break ties by cumulative loss of preferred tail padding, then clock.
    for i in range(1, size):
        j = i
        item = indices[i]
        while j > 0:
            prev = indices[j - 1]
            if rows[prev, 0] != rows[item, 0] or (rows[prev, 5], rows[prev, 1]) <= (
                rows[item, 5],
                rows[item, 1],
            ):
                break
            indices[j] = prev
            j -= 1
        indices[j] = item
    return indices


@njit(cache=True)
def _search(
    edges, left, ends, meta, reserve, duration, maximum, voice, offsets, rate, bounds, upper, seed
):
    """Merge identical states. A narrow first pass supplies only a cost ceiling."""
    optimistic, early, lower, earliest, step, grid = bounds
    n = len(reserve) - 1
    # Cost, end*2+brief, parent, incoming edge, start and lost tail padding.
    prefix = np.empty((4 * (n + 1), 6), np.int64)
    prefix[0] = 0
    current = np.empty((256, 6), np.int64)
    begin = np.zeros(n + 2, np.int64)
    begin[1] = 1
    positions = {0: 0}
    opt = np.empty((12, 3), np.int64)
    for pos in range(1, n + 1):
        positions.clear()
        size = 0
        ceiling = upper - lower[pos, 0]
        for k in range(ends[pos], ends[pos + 1]):
            start = left[k]
            static, need, onset, offset, future = edges[k, :5]
            budget = ceiling - static
            for prev in range(begin[start], begin[start + 1]):
                price, key = prefix[prev, :2]
                if not seed and price > budget - optimistic[k]:
                    break
                prior = key // 2
                if prior + need > reserve[pos]:
                    continue
                if not seed and price + LATE * (prior - onset) > budget:
                    continue
                if not seed and grid.shape[1]:
                    slot = (prior + need - earliest[pos]) // step[pos]
                    if price + static + optimistic[k] + grid[pos, slot] > upper:
                        continue
                count = clocks(
                    edges[k],
                    prior,
                    key % 2,
                    reserve[pos],
                    duration,
                    maximum,
                    opt,
                    meta[k],
                    start,
                    pos,
                    voice,
                    offsets,
                    rate,
                )
                for j in range(count):
                    a, b, amount = opt[j]
                    total = price + amount
                    if b > reserve[pos] or (not seed and total > ceiling):
                        continue
                    dest = 2 * b + int(b - a < 1000)
                    end = min(duration, offset + 240, max(offset, future - 120))
                    loss = prefix[prev, 5] + max(0, end - max(b, offset))
                    idx = positions[dest] if dest in positions else -1
                    if idx < 0:
                        if size == len(current):
                            current = _expand(current, size)
                        positions[dest] = idx = size
                        size += 1
                    elif (total, loss) >= (current[idx, 0], current[idx, 5]):
                        continue
                    current[idx, 0], current[idx, 1] = total, dest
                    current[idx, 2], current[idx, 3] = prev, k
                    current[idx, 4], current[idx, 5] = a, loss
        used = begin[pos]
        if size:
            order = _order(current, size)
            # Keep the earliest exit alongside the cheapest initial routes.
            first = order[0]
            if seed:
                for idx in order:
                    if current[idx, 1] // 2 < current[first, 1] // 2:
                        first = idx
            seen = 0
            for j, idx in enumerate(order):
                row = current[idx]
                if seed:
                    if j >= 3 and idx != first:
                        continue
                else:
                    if grid.shape[1]:
                        slot = (row[1] // 2 - earliest[pos]) // step[pos]
                        if row[0] + grid[pos, slot] > upper:
                            continue
                    valid = True
                    for slope in range(1, lower.shape[1]):
                        if row[0] + lower[pos, slope] + slope * LATE * (row[1] // 2) > upper:
                            valid = False
                            break
                    if not valid:
                        continue
                    if row[1] // 2 <= early[pos]:
                        bit = 1 << (row[1] % 2)
                        if seen & bit:
                            continue
                        seen |= bit
                if used == len(prefix):
                    prefix = _expand(prefix, used)
                prefix[used] = row
                used += 1
        begin[pos + 1] = used
    path = np.empty((n, 4), np.int64)
    if begin[n] == begin[n + 1]:
        return INF, 0, path[:0]
    idx = begin[n]
    cost, loss = prefix[idx, 0], prefix[idx, 5]
    length = 0
    pos = n
    while idx:
        length += 1
        k = prefix[idx, 3]
        path[-length, 0], path[-length, 1] = k, pos
        path[-length, 2], path[-length, 3] = prefix[idx, 4], prefix[idx, 1] // 2
        idx = prefix[idx, 2]
        pos = left[k]
    return cost, loss, path[n - length :]


def solve_screens(x, words, layout, costs):
    """Return source spans and integer milliseconds at the best feasible reading rate."""
    voice, offsets = voice_intervals(x)
    winner = None
    for rate, loss, edges, left, ends, meta, reserve, breaks in screens(x, words, layout, costs):
        data = (edges, left, ends, meta, reserve, x.D, layout.max_ms, voice, offsets, rate)
        bounds = clock_bounds(*data)
        upper, _, _ = _search(*data, bounds, INF, True)
        cost, debt, route = _search(*data, bounds, upper, False)
        if len(route):
            path = [
                (int(left[k]), end, start, stop, int(breaks[k]))
                for k, end, start, stop in route.tolist()
            ]
            candidate = (cost + 450000 * loss, debt, loss, path, rate)
            if winner is None or candidate < winner:
                winner = candidate
    if winner is None:
        raise DisplayCapacityError("No complete screen timing path fits the requested constraints")
    return winner[3], winner[4]
