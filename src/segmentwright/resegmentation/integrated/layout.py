"""Compatibility costs and representation of candidate screen spans."""

import numpy as np
from numba import njit


@njit
def costs(start, end, quiet, turn, timed, layout):
    # Bound span search to 64 characters (above the observed maximum).
    n = len(start)
    out = np.full((n + 1, 65), 1e8)
    for j in range(1, n + 1):
        hidden = 0.0
        for size in range(1, min(j, 64) + 1):
            i = j - size
            if size > 1:
                hidden += quiet[i + 1] + turn[i + 1]
            loss = hidden + 0.009 * max(0, size - 17) ** 2 + 0.044 * max(0, size - 32) ** 2
            if size == 1:
                loss += 0.12
            if timed:
                duration = max(0.01, end[j - 1] - start[i])
                loss += min(1.0, 0.095 * max(0.0, size - 20 * duration))
                loss += min(1.65, 0.35 * max(0.0, duration - 6.0))
                loss += max(0.0, 0.46 - duration) * 1.3
            if size > 20:
                # A two-line display can absorb moderate length on a natural break.
                wrap = 1.0
                for mid in range(i + max(1, size - 20), min(j, i + 21)):
                    wrap = min(wrap, layout[mid] + 0.02 * abs(2 * mid - i - j))
                loss += wrap
            out[j, size] = loss
    return out


def cost_matrix(rec, groups):
    rows = rec["x"]
    timed = "time" in groups

    def hidden(x):
        if not timed:
            return 0.0
        g = x.get("time.gap", 0)
        return min(2.5, 0.7 * max(0, g - 0.48)) * (0.65 if x.get("time.weak") else 1)

    quiet = np.array([hidden(x) for x in rows], dtype=float)
    turn = np.array([0.65 if "voice" in groups and x.get("voice.32.clear") else 0.0 for x in rows])
    layout = np.array([wrap_cost(x, groups) for x in rows])
    return costs(np.array(rec["start"]), np.array(rec["end"]), quiet, turn, timed, layout)


def wrap_cost(x, groups):
    return (
        0.18
        + 0.50 * ("morph" in groups and (not x.get("morph.edge") or bool(x.get("morph.block"))))
        + 0.23 * ("syn" in groups and not x.get("syn.bun"))
        + 0.8 * ("txt" in groups and bool(x.get("txt.bad")))
    )


FULL = ["txt", "gram", "morph", "syn", "time", "vad", "voice"]


FEATS = [
    "time.gap",
    "vad.quiet",
    "voice.32.diff",
    "voice.32.clear",
    "morph.edge",
    "morph.block",
    "syn.bun",
    "syn.cross",
    "syn.clause",
    "txt.stop",
    "txt.end",
    "txt.bad",
    "llm.medium",
    "time.edge",
    "time.weak",
    "voice.32.dual",
    "txt.soft",
    "morph.final",
]


INSIDE = [0, 1, 2, 3, 5, 6, 8, 9, 12, 14, 15, 16, 17]


def base(rec):
    return (
        np.array(rec["start"], float),
        np.array(rec["end"], float),
        np.array([[r.get(f, 0.0) for f in FEATS] for r in rec["x"]], dtype="float32"),
    )


@njit
def features(a, b, rows, pairs, inside):
    n = len(a)
    width = len(inside)
    nf = rows.shape[1]
    out = np.zeros((len(pairs), 7 + 2 * nf + 2 * width), np.float32)
    for i in range(len(pairs)):
        left = pairs[i, 0]
        r = pairs[i, 1]
        dur = max(0.01, b[r - 1] - a[left])
        out[i, 0] = r - left
        out[i, 1] = dur
        out[i, 2] = min(40.0, (r - left) / dur)
        out[i, 3] = left == 0
        out[i, 4] = r == n
        out[i, 5] = min(10.0, a[r] - a[left]) if r < n else dur
        out[i, 6] = min(10.0, b[r - 1] - b[left - 1]) if left > 0 else dur
        for j in range(nf):
            out[i, 7 + j] = rows[left, j]
            out[i, 7 + nf + j] = rows[r, j]
        off = 7 + 2 * nf
        for p in range(left + 1, r):
            for j in range(width):
                z = rows[p, inside[j]]
                out[i, off + j] = max(out[i, off + j], z)
                out[i, off + j + width] += z
    return out


def span_rows(rec, candidates):
    pairs = np.asarray(candidates, dtype=np.int32)
    assert np.all(
        (pairs[:, 0] >= 0) & (pairs[:, 1] > pairs[:, 0]) & (pairs[:, 1] <= len(rec["text"]))
    )
    return features(*base(rec), pairs, np.asarray(INSIDE, dtype=np.int32))


@njit
def values(a, b, ps, marks, pairs):
    n = len(a)
    out = np.zeros((len(pairs), 34), np.float32)
    for ix in range(len(pairs)):
        i, j = pairs[ix]
        dur = max(0.01, b[j - 1] - a[i])
        size = j - i
        lo = min(len(ps) - 1, max(0, round(a[i] * 100)))
        hi = min(len(ps) - 1, max(lo, round(b[j - 1] * 100)))
        sec = ps[hi] - ps[lo]
        v = out[ix]
        v[0] = 1
        v[1] = sec[0] / 100
        v[2] = sec[0] / max(1, hi - lo)
        v[3] = np.sum(sec[2:] >= 12)
        v[4] = sec[1] / 100
        v[5] = sec[1] / max(1, hi - lo)
        v[8] = a[i] - b[i - 1] if i else 0.0
        v[9] = a[j] - b[j - 1] if j < n else 0.0
        m = max(0, i - 30)
        h = min(n, j + 30)
        local = max(0.01, b[h - 1] - a[m]) / (h - m)
        v[10] = size * local / dur
        v[12] = dur + min(0.5, max(0.0, v[9]))
        v[13] = size / v[12]
        v[14] = 16 - size
        v[15] = 32 - size
        v[20] = marks[i, 4]
        v[21] = marks[j, 5]
        v[22] = marks[i, 6]
        v[23] = marks[j, 6]
        v[24] = marks[i, 7]
        v[25] = marks[j, 7]
        v[26] = marks[i, 8]
        v[27] = marks[j, 8]
        best = -1e8
        for p in range(i + 1, j):
            unit, switch, natural, gap = marks[p, :4]
            v[0] += unit
            if unit:
                v[6] = max(v[6], a[p] - a[i])
            if switch:
                v[7] = max(v[7], a[p] - a[i])
            v[11] = max(v[11], gap / local)
            left = p - i
            right = j - p
            cand = natural + unit - 0.1 * abs(left - right) - 0.4 * max(0, max(left, right) - 16)
            if cand > best:
                best = cand
                v[16] = left
                v[17] = right
                v[18] = abs(left - right) / size
                v[19] = 16 - max(left, right)
            v[28] = max(v[28], marks[p, 6])
            v[29] += marks[p, 6]
            v[30] = max(v[30], marks[p, 7])
            v[31] = max(v[31], marks[p, 6] - marks[p, 7])
            v[32] = max(v[32], marks[p, 8])
            v[33] += marks[p, 8]
    return out
