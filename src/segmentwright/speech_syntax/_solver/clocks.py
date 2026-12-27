"""Base clock proposals for the global display search."""

from numba import njit

INF = 1 << 57


@njit(cache=True)
def _times(edge, prior, limit, duration, maximum, options):
    """Propose at most five clocks, in preference order for exact ties."""
    _, minimum, onset, offset, future, _, extra, extra_end = edge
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
    return n
