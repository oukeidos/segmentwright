def scan(x):
    for p in sorted(x.legal):
        a, b = x.bounds(p)
        if x.Z[p]["q"] < 1000 or b - a < 1000 or p in x.turns | x.split21 | x.same20:
            continue
        s = next((v for v in x.tl["spans"] if v["start"] < p < v["end"]), None)
        if not s:
            continue
        obs = [
            o
            for o in x.raw["observations"]
            if not o["ambiguous"] and {p - 1, p} <= set(o["indices"])
        ]
        yield (s, p, a, b, obs)
