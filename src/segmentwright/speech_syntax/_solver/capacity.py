import unicodedata as ud
from itertools import pairwise

from .unicode import NO_BREAK, units


class DisplayCapacityError(ValueError):
    pass


class ReadingTimeShortfall(DisplayCapacityError):
    """No route fits at this reading time. A shorter allowance is feasible."""

    def __init__(self, ms_per_char):
        self.ms_per_char = ms_per_char
        super().__init__(f"Display requires at most {ms_per_char} ms per character")


def tail_schedule(duration, length, screens, ms_per_char):
    """Compute latest starts on the active graph without changing its boundaries."""
    # Sweep backwards once per trial. A path feasible at a given rate also
    # fits every smaller per-character allowance, keeping the 500 ms floor.
    edges = sorted(set(screens), key=lambda edge: -edge[1])

    def latest_starts(rate):
        latest = [-1] * (length + 1)
        latest[length] = duration
        for start, end in edges:
            minimum = max(500, rate * (end - start))
            if minimum <= 7000:
                latest[start] = max(latest[start], latest[end] - minimum)
        return latest

    latest = latest_starts(ms_per_char)
    if latest[0] >= 0:
        return latest
    low, high = 0, ms_per_char
    while high - low > 1:
        trial = (low + high) // 2
        if latest_starts(trial)[0] >= 0:
            low = trial
        else:
            high = trial
    if low:
        raise ReadingTimeShortfall(low)
    raise DisplayCapacityError("No complete display path with the minimum cue duration")


def fallback(t, points, width, inside=None):
    chosen = set()
    ends = [b for a, b in units(t)]
    assert set(points) - {0} <= set(ends)
    for i, j in pairwise(points):
        if j - i <= width:
            continue
        candidates = [p for p in ends if i < p <= j]
        best = {i: (0, 0, 0, 0, ())}
        for p in candidates:
            offers = []
            for q in range(max(i, p - width), p):
                if q not in best or not t[q:p].strip():
                    continue
                n, z, k, c, path = best[q]
                punctuation = p < j and (
                    ud.category(t[p]) in ("Po", "Pe", "Pf")
                    or ud.category(t[p - 1]) in ("Ps", "Pi")
                    or bool(NO_BREAK.fullmatch(t[p]) or NO_BREAK.fullmatch(t[p - 1]))
                )
                mid = bool(inside and p < j and inside.get(p, {}).get("inside"))
                offers.append(
                    (n + 1, z + int(punctuation), k + int(mid), c + (p - q) ** 2, path + (p,))
                )
            if offers:
                best[p] = min(offers)
        if j not in best:
            raise DisplayCapacityError((i, j, width))
        chosen.update(best[j][-1][:-1])
    return chosen
