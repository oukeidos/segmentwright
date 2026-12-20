"""Semi-Markov maximum with the next onset and previous short-screen bit in its state."""

import numpy as np
from numba import njit
from scipy.optimize import isotonic_regression

DELTA = np.array([-640, -320, -160, 0, 160, 400, 800], dtype=np.int32)


def grid(anchors, limit):
    n = len(anchors)
    assert limit > n and np.all(np.diff(anchors) > 0)
    q = np.empty((n + 1, len(DELTA)), np.int32)
    q[:n] = (anchors[:, None] + DELTA).clip(0, limit - 1)
    q[n] = limit
    return q


@njit(inline="always")
def residual(x):
    # Rounded absolute error near zero, then linear. Extreme aligner failures are capped.
    x = abs(x)
    if x < 0.2:
        return 2.5 * x * x
    return min(2.0, x - 0.1)


@njit(nogil=True)
def options(t, a, b, clocks, mode, only):
    # mode 0 = learned, 1 = padded, 2 = duration-only (fixed onset/offset heuristic).
    n = len(a)
    width = t.shape[1]
    shape = (n + 1, 65, width, width, 2)
    cost = np.full(shape, np.float32(1e8), np.float32)
    finish = np.zeros(shape, np.int32)
    for j in range(1, n + 1):
        for d in range(1, min(j, 64) + 1):
            if only[j] >= 0 and only[j] != d:
                continue
            i = j - d
            target, s0, e0, lag, padded = clocks[j, d]
            if mode == 1:
                target = padded
            if mode > 0:
                s0 = a[i] - 0.16
                e0 = b[j - 1] + max(0.0, min(0.5, padded - (b[j - 1] - a[i])))
            for p in range(width):
                start = t[i, p]
                if p and start == t[i, p - 1]:
                    continue
                sec = start * 0.001
                lead = max(0.0, lag + a[i] - sec - 1.0) if lag > 0.0 else 0.0
                initial = 0.9 * residual(sec - s0) + 0.28 * min(2.0, lead)
                desired = round(1000 * (0.65 * (sec + target) + 0.35 * e0))
                for u in range(width):
                    nxt = np.int64(t[j, u])
                    if nxt <= start or (u and nxt == t[j, u - 1]):
                        continue
                    for end in (
                        desired,
                        round(e0 * 1000),
                        start + round(target * 1000),
                        nxt,
                        start + max(1000, round(d / 14.0 * 1000)),
                        start + 999,
                    ):
                        end = max(start + 1, min(nxt, end))
                        dur = (end - start) * 0.001
                        short = int(end - start < 1000)
                        penalty = (
                            initial
                            + 1.3 * residual(dur - target)
                            + 0.7 * residual(end * 0.001 - e0)
                        )
                        penalty += (
                            2.0 * max(0.0, 0.85 - dur)
                            + 1.5 * max(0.0, d / 14.0 - dur)
                            + 0.24 * max(0.0, dur - 6.0)
                        )
                        if j < n and nxt > end:
                            penalty += 0.16 * max(0.0, 1.0 - (nxt - end) * 0.001 / 0.4)
                        if penalty < cost[j, d, p, u, short]:
                            cost[j, d, p, u, short] = penalty
                            finish[j, d, p, u, short] = end
    return cost, finish


@njit(nogil=True)
def decode(utility, line, t, cost, finish, weight, credit, only, chain=0.55):
    n = len(t) - 1
    width = t.shape[1]
    best = np.full((n + 1, width, 2), -1.0e30)
    back = np.zeros((n + 1, width, 2, 4), np.int32)
    best[0, :, 0] = 0.0
    for j in range(1, n + 1):
        for d in range(1, min(j, 64) + 1):
            if only[j] >= 0 and only[j] != d:
                continue
            i = j - d
            value = utility[j, d] + (credit if j < n else 0.0)
            for p in range(width):
                not_short = best[i, p, 0]
                short = best[i, p, 1]
                if max(not_short, short) < -1.0e20:
                    continue
                for s in range(2):
                    alt = short - s * chain * weight
                    prev = int(alt > not_short)
                    score = max(not_short, alt) + value
                    for u in range(width):
                        c = cost[j, d, p, u, s]
                        if c > 1e6:
                            continue
                        v = score - weight * c
                        if v > best[j, u, s]:
                            best[j, u, s] = v
                            back[j, u, s, 0] = i
                            back[j, u, s, 1] = p
                            back[j, u, s, 2] = prev
                            back[j, u, s, 3] = finish[j, d, p, u, s]
    j = n
    u = 0
    s = int(best[n, 0, 1] > best[n, 0, 0])
    top = best[n, 0, s]
    assert top > -1.0e20
    out = np.empty((n, 5), np.int32)
    count = 0
    while j:
        i, p, prev, end = back[j, u, s]
        assert i < j
        out[count, 0] = i
        out[count, 1] = j
        out[count, 2] = line[j, j - i]
        out[count, 3] = t[i, p]
        out[count, 4] = end
        count += 1
        j = i
        u = p
        s = prev
    return out[:count][::-1].copy(), top


def restrictions(n, cuts=None):
    if cuts is None:
        return np.full(n + 1, -1, np.int32)
    path = np.array([0, *cuts, n])
    only = np.zeros(n + 1, np.int32)
    only[path[1:]] = np.diff(path)
    return only


def check(out, n, limit):
    i, j, p, s, e = out.T
    assert i[0] == 0 and j[-1] == n and np.array_equal(i[1:], j[:-1])
    assert np.all((j > i) & (j <= i + 64))
    assert np.all((p == 0) | ((p > i) & (p < j)))
    assert s[0] >= 0 and np.all(e > s) and np.all(e[:-1] <= s[1:]) and e[-1] <= limit


def offsets(out):
    return out[:-1, 1].tolist(), out[out[:, 2] != 0, 2].tolist()


class InfeasibleTiming(ValueError):
    """A valid layout can still need more display time than the clip provides."""

    def __init__(self, message, *keys):
        super().__init__(message)
        self.keys = keys


def protect(rows, limit, lower=0):
    out = np.array(rows, dtype=np.int64, copy=True)
    i, j, _, s, e = out.T
    floor = np.maximum(500, ((j - i) * 1000 + 13) // 14)
    minimum = np.maximum(floor, np.minimum(1000, e - s))
    if minimum.sum() > limit - lower:
        minimum = floor
    if minimum.sum() > limit - lower:
        raise InfeasibleTiming("Not enough PCM time for 500ms and 14 CPS")
    shifts = np.column_stack([np.zeros_like(minimum), minimum]).ravel().cumsum()
    raw = isotonic_regression(out[:, 3:].ravel() - lower - shifts).x.clip(
        0, limit - lower - shifts[-1]
    )
    # Restore integral duration offsets *after* rounding. Equal half-ms values remain tied.
    out[:, 3:] = (lower + np.rint(raw).astype(np.int64) + shifts).reshape(-1, 2)
    assert np.all(out[:, 4] - out[:, 3] >= floor)
    assert np.all(out[:-1, 4] <= out[1:, 3])
    return out.tolist()


def join(left, right, mode="balanced"):
    """Absolute ms. Trim colliding outer cues only. Reject infeasible local repair."""
    i, j, _, s, e = left
    u, v, _, a, b = right
    if e <= a:
        return e, a
    low, high = max(a, s + 1), min(e, b - 1)
    if high < low:
        raise InfeasibleTiming("requires a wider time window")
    if mode == "balanced":
        lower_cut = max(low, s + 500, s + ((j - i) * 1000 + 13) // 14)
        h = min(high, b - 500, b - ((v - u) * 1000 + 13) // 14)
        if lower_cut <= h:
            low, high = lower_cut, h
    else:
        assert mode == "clip"
    cut = min(high, max(low, a if mode == "clip" else (e + a) // 2))
    return cut, cut


def connect(clock, chunks):
    """Protect and join PCM-relative rows. chunks[k]=(media_key, absolute_lo_ms, pcm_limit_ms)."""
    from collections import defaultdict
    from itertools import pairwise

    groups = defaultdict(list)
    bounds = {}
    neighbors = defaultdict(set)
    x = {}
    for k, rows in clock.items():
        video, lo, limit = chunks[k]
        groups[video].append((lo, k))
        try:
            x[k] = protect(rows, limit)
        except InfeasibleTiming as exc:
            raise InfeasibleTiming(str(exc), k) from exc
        bounds[k] = [0, limit]
    for group in groups.values():
        for (lo, k), (lo2, q) in pairwise(sorted(group)):
            left, right = x[k][-1].copy(), x[q][0].copy()
            left[3:] = [t + lo for t in left[3:]]
            right[3:] = [t + lo2 for t in right[3:]]
            if left[4] > right[3]:
                try:
                    end, start = join(left, right)
                except InfeasibleTiming as exc:
                    raise InfeasibleTiming(str(exc), k, q) from exc
                neighbors[k].add(q)
                neighbors[q].add(k)
                bounds[k][1] = end - lo
                bounds[q][0] = start - lo2
    for k, (lo, hi) in bounds.items():
        if lo or hi < chunks[k][2]:
            # Clip boundary cues then restore the duration floor within the available interval.
            x[k][0][3] = max(lo, x[k][0][3])
            x[k][-1][4] = min(hi, x[k][-1][4])
            try:
                x[k] = protect(x[k], hi, lo)
            except InfeasibleTiming as exc:
                raise InfeasibleTiming(str(exc), k, *neighbors[k]) from exc
    for group in groups.values():
        for (lo, k), (lo2, q) in pairwise(sorted(group)):
            if x[k][-1][4] + lo > x[q][0][3] + lo2:
                raise ValueError("join still overlaps")
    return x
