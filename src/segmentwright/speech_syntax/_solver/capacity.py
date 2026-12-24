import unicodedata as ud
from itertools import pairwise

from ...subtitle_spec import MAX_CUE_MS, MIN_CUE_MS
from .unicode import NO_BREAK, units


class DisplayCapacityError(ValueError):
    pass


class ReadingTimeShortfall(DisplayCapacityError):
    """No route fits at this reading time. A shorter allowance is feasible."""

    def __init__(self, ms_per_char):
        self.ms_per_char = ms_per_char
        super().__init__(f"Display requires at most {ms_per_char} ms per character")


def tail_schedule(
    duration,
    length,
    screens,
    ms_per_char,
    *,
    min_ms=MIN_CUE_MS,
    max_ms=MAX_CUE_MS,
    strict_cps=False,
):
    """Compute latest starts on the active graph without changing its boundaries."""
    # Sweep backwards once per trial. A path feasible at a given rate also
    # fits every smaller per-character allowance, keeping the same cue floor.
    edges = sorted(set(screens), key=lambda edge: -edge[1])

    def latest_starts(rate):
        latest = [-1] * (length + 1)
        latest[length] = duration
        for start, end in edges:
            minimum = max(min_ms, rate * (end - start))
            if minimum <= max_ms:
                latest[start] = max(latest[start], latest[end] - minimum)
        return latest

    latest = latest_starts(ms_per_char)
    if latest[0] >= 0:
        return latest
    if strict_cps:
        raise DisplayCapacityError(
            f"No complete display path with strict CPS ({ms_per_char} ms per character) "
            f"and cue durations of {min_ms}–{max_ms} ms"
        )
    low, high = 0, ms_per_char
    while high - low > 1:
        trial = (low + high) // 2
        if latest_starts(trial)[0] >= 0:
            low = trial
        else:
            high = trial
    if low:
        raise ReadingTimeShortfall(low)
    raise DisplayCapacityError(
        f"No complete display path with the minimum cue duration of {min_ms} ms"
    )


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
            raise DisplayCapacityError(
                f"Cannot fit characters {i}–{j} in lines of {width} without splitting a grapheme "
                "or creating a blank line"
            )
        chosen.update(best[j][-1][:-1])
    return chosen
