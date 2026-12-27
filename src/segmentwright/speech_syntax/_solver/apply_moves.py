from .graph import refresh


def apply(x, e):
    i, j, p = (e["lo"], e["hi"], e["p"])
    start, end = (e["start"], e["end"])
    q = e["edge"]
    assert q not in x.turns | x.split21 | x.same20
    for n in range(i, j):
        x.voice[n] = []
        x.defend[n] = (start, end)
        x.clash.discard(n)
    for n in range(min(p, q), max(p, q) + 1):
        if n == q:
            a, b = x.bounds(n)
            if q < p:
                b = start
            else:
                a = end
            x.Z[n] = dict(x.Z[n], l=a, r=b, g=b - a)
            (row,) = [r for r in x.tl["spans"] if r["end"] == q]
            assert row["relation"] == "undetermined"
            row["edge_ms"] = [a, b]
        else:
            t = end if n == j else start
            x.Z[n] = dict(x.Z[n], l=t, r=t, q=0, g=0, J=0)
    refresh(x, range(i, j + 1))
    assert x.ac[-1]["timeline"] == x.tl
