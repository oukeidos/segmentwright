from copy import copy

from . import display as lay
from . import speech as sound


def apply(x, k, event, mode):
    from .offset import _project

    p, q = (event["p"], event["q"])
    left_index, r = event["original"]
    if mode == "phrase":
        x.T[p - 1][0]
        for i, j, start, end in event["chunks"]:
            for ch in range(i, j):
                x.voice[ch] = []
                x.defend[ch] = (start, end)
                x.clash.discard(ch)
                if ch in x.Z:
                    x.Z[ch] = dict(x.Z[ch], l=start, r=start, q=0, g=0, J=0)
        z = x.T[q][0]
        start = event["chunks"][-1][-1]
        x.Z[q] = dict(
            x.Z[q], l=start, r=z, q=min(z - start, x.raw["Z"][str(p)]["q"]), g=z - start, J=0
        )
        g = lay.boot21.g
        fresh = copy(x)
        orig = g.read
        doc = dict(
            text=x.text,
            scores={
                str(k): dict(available=True, usable=v["available"], inside=v["inside"], L=v["L"])
                for k, v in x.scores.items()
            },
        )
        try:
            g.read = lambda _: doc
            g.prepare(fresh, x.options)
        finally:
            g.read = orig
        for i in range(p, q + 1):
            x.term[i] = fresh.term[i]
            x.hard.discard(i)
            x.conflict.pop(i, None)
            if i in fresh.hard:
                x.hard.add(i)
            if i in fresh.conflict:
                x.conflict[i] = fresh.conflict[i]
    _project(x, k, [dict(head=q, gap=p)], True, sound)
