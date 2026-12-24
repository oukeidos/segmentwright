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
    D = r.x.D
    m = max(500, profile(r.x.w).ms_per_char * (h - left_index))
    goal = max(1000, m)
    head = max(0, a - 120)
    future = int(r.tim[h])
    tail = min(D, z + 240, max(future - 120, z) if future >= z else D)
    t = max(prev, min(head, D - goal))
    opts = {
        (t, min(D, t + 7000, max(t + goal, tail))),
        (max(t, min(a, D - m)), min(D, t + 7000, max(t + m, z))),
    }
    if left_index in r.extra or h in r.extra or (m < 1000 and z - a < 1000):
        v = max(prev, min(head, z - goal))
        opts.add((v, min(D, v + 7000, max(v + goal, z))))
        if h in r.extra:
            end = min(z + 240, future)
            opts.add((max(prev, min(head, end - goal)), min(end, D)))
    return sorted(((s, e) for s, e in opts if prev <= s and m <= e - s <= 7000 and (e <= D)))
