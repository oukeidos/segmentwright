from .profile import profile


def release(x, support):
    phrases = {}
    for span in x.tl["spans"]:
        p = span["end"]
        if p >= x.N:
            continue
        left, right = span["edge_ms"]
        agreed = len(span["right"]["options"]) == len(x.alternatives["paths"])
        if p not in x.turns | x.split21:
            if x.cut(p) >= 2 or not (agreed or right - left >= 650):
                continue
        start = support[p][0]
        phrases[p] = (max(0, min(start, right) - 650), max(start, right))
    return phrases


def times(r, edge, prev):
    _, left_index, h, _, a, z = edge
    opts, _ = options(r.x, left_index, h, a, z, r.tim, prev, r.extra)
    return sorted(opts)


def options(x, left_index, h, a, z, ts, prev, extra):
    """Mirror clocks._times for Python refinements, cost checks and syntax rewrites."""
    layout = profile(x.w)
    D, maximum = x.D, layout.max_ms
    m = max(layout.min_ms, layout.ms_per_char * (h - left_index))
    goal = min(maximum, max(1000, m))
    if m > maximum or prev + m > D:
        return set(), goal
    head = max(0, a - 120)
    future = int(ts[h]) if h < x.N else D
    tail = min(D, z + 240, max(future - 120, z) if future >= z else D)
    t = max(prev, min(head, D - goal))
    opts = {
        (t, min(D, t + maximum, max(t + goal, tail))),
        (max(t, min(a, D - m)), min(D, t + maximum, max(t + m, z))),
    }
    if hasattr(x, "dead30"):
        cap = x.dead30[h]
        if prev + m <= cap and max(t + goal, tail) > cap:
            s = min(t, cap - m)
            opts.add((s, min(cap, s + maximum, max(s + m, z))))
    if left_index in extra or h in extra or (m < 1000 and z - a < 1000):
        v = max(prev, min(head, z - goal))
        opts.add((v, min(D, v + maximum, max(v + goal, z))))
        if h in extra:
            end = min(z + 240, future)
            opts.add((max(prev, min(head, end - goal)), min(end, D)))
    return {(s, e) for s, e in opts if prev <= s and m <= e - s <= maximum and e <= D}, goal
