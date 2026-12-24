from . import display as lay
from . import shape as a
from . import speech as sound
from .display_source import sha


def transfer(r, y, inv, expected):
    out = {}
    lost = moved = 0
    for v, n in inv.items():
        seq = tuple(y.ids.get(r.arr[i][1:4]) for i in v)
        if None in seq:
            lost += 1
            continue
        assert seq not in out
        out[seq] = n
        moved += seq != v
    if expected is not None:
        assert expected == dict(emptied=lost, reindexed=moved, kept=len(out)), (
            expected,
            lost,
            moved,
        )
    return out


def witness(r, path, inv, tickets):
    ids = [r.ids[a.shape(c)] for c in path]
    ways = {(0, 0): []}
    for i, v in enumerate(ids):
        for j in range(len(tickets) + 1):
            if (i, j) not in ways:
                continue
            p = ways[i, j]
            if v < len(r.active):
                ways[i + 1, j] = p
            for m in range(1, min(3, len(ids) - i) + 1):
                group = tuple(ids[i : i + m])
                if j < len(tickets) and inv.get(group) == tickets[j]:
                    ways[i + m, j + 1] = p + [(i, tickets[j], group)]
    return ways.get((len(ids), len(tickets)))


__all__ = ["lay", "sha", "sound"]
