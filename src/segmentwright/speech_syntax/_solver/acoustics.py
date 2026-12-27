import unicodedata as ud
from collections import Counter

from .unicode import CONT, boundaries, identity, interior, terminal


def position_key(t, start, end):
    return identity(t[start:end])


def evidence(x):
    counts = Counter()
    for o in x["observations"]:
        ids = o["indices"]
        if not ids or o["ambiguous"]:
            continue
        t = x["text"]
        a = min(ids)
        b = max(ids) + 1
        while b < len(t) and ud.category(t[b]).startswith("M"):
            b += 1
        if o["exact"] and identity(o["text"]) != position_key(t, a, b):
            counts["not_literal"] += 1
            o["exact"] = False
            o["ambiguous"] = True
            o["left"] = o["right"] = False
    return counts


def explicit(t, p):
    while p and (t[p - 1].isspace() or ud.category(t[p - 1]) in ("Pe", "Pf")):
        p -= 1
    return bool(
        p and (terminal(t, p - 1) or (CONT.fullmatch(t[p - 1]) and (not interior(t, p - 1))))
    )


def lexical_cost(t, p):
    return bool(
        p not in boundaries(t)
        and (not t[p - 1].isspace())
        and (not t[p].isspace())
        and (t[p - 1].isalnum() and t[p].isalnum() or interior(t, p - 1) or interior(t, p))
    )
