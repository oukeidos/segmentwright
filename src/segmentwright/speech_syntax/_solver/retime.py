from .graph import refresh
from .offset import _project


def apply(x, k, event):
    p, q = event["p"], event["q"]
    for i, j, start, end in event["chunks"]:
        for ch in range(i, j):
            x.voice[ch] = []
            x.defend[ch] = (start, end)
            x.clash.discard(ch)
            if ch in x.Z:
                x.Z[ch] = dict(x.Z[ch], l=start, r=start, q=0, g=0, J=0)
    z = x.T[q][0]
    start = event["chunks"][-1][-1]
    x.Z[q] = dict(x.Z[q], l=start, r=z, q=min(z - start, x.raw["Z"][str(p)]["q"]), g=z - start, J=0)
    refresh(x, range(p, q + 1))
    _project(x, k, [dict(head=q, gap=p)])
