import unicodedata as ud
from bisect import bisect_left
from functools import lru_cache

import regex

G = regex.compile("\\X")
BOUNDARY = regex.compile("\\b", regex.WORD)
TERMINAL = regex.compile("\\p{Sentence_Terminal}")
CONT = regex.compile("\\p{Sentence_Break=SContinue}")
CONNECT = regex.compile(
    "[\\p{Word_Break=Single_Quote}\\p{Word_Break=MidLetter}\\p{Word_Break=MidNumLet}\\p{Pd}]"
)


def units(t):
    return [v.span() for v in G.finditer(t)]


def textunit(t):
    return any(ud.category(c)[0] in "LNS" for c in t)


def interior(t, i):
    return (
        0 < i < len(t) - 1
        and t[i - 1].isalnum()
        and t[i + 1].isalnum()
        and (
            CONNECT.fullmatch(t[i])
            or (ud.category(t[i]) == "Po" and t[i - 1].isnumeric() and t[i + 1].isnumeric())
        )
    )


def terminal(t, i):
    return bool(TERMINAL.fullmatch(t[i]) and (not interior(t, i)))


def identity(t):
    u = ud.normalize("NFC", ud.normalize("NFKC", t).casefold())
    return " ".join(
        "".join(
            (
                c
                for k, c in enumerate(u)
                if c.isspace() or ud.category(c)[0] in "LNMS" or interior(u, k)
            )
        ).split()
    )


@lru_cache(256)
def boundaries(t):
    words = {v.start() for v in BOUNDARY.finditer(t)}
    return frozenset(
        (
            i
            for _, i in units(t)
            if i < len(t)
            and i in words
            and (ud.category(t[i]) not in ("Pe", "Po", "Pf", "Mn", "Mc", "Me"))
            and (ud.category(t[i - 1]) not in ("Ps", "Pi"))
            and (not (ud.category(t[i - 1]).startswith("P") and (i == 1 or t[i - 2].isspace())))
            and (not t[i - 1].isspace())
            and (not (interior(t, i) or interior(t, i - 1)))
        )
    )


@lru_cache(256)
def lexical(t):
    return tuple(((a, b) for a, b in units(t) if textunit(t[a:b])))


class View:
    def __init__(self, t, legal=None):
        self.t = t
        self.steps = lexical(t)
        self.starts = [a for a, b in self.steps]
        self.ends = [b for a, b in self.steps]
        self.valid = boundaries(t) if legal is None else boundaries(t) & frozenset(legal)
        self.slots = {}
        for p in sorted(self.valid):
            ix = bisect_left(self.starts, p)
            if 0 < ix < len(self.steps) and self.ends[ix - 1] <= p:
                self.slots.setdefault(ix, p)

    def at(self, p):
        ix = bisect_left(self.starts, p)
        return self.slots.get(ix)

    def before(self, p):
        i = bisect_left(self.starts, p)
        return self.starts[i - 1] if i else None

    def after(self, p):
        i = bisect_left(self.starts, p)
        return self.starts[i] if i < len(self.starts) else None

    def pos(self, i):
        if i is None:
            return None
        j = bisect_left(self.ends, i + 1)
        return j if j < len(self.ends) and self.starts[j] <= i else None

    def adjacent(self, i, j):
        a, b = (self.pos(i), self.pos(j))
        return a is not None and b == a + 1

    def span(self, i, j):
        return [a for a, b in self.steps[bisect_left(self.starts, i) : bisect_left(self.starts, j)]]
