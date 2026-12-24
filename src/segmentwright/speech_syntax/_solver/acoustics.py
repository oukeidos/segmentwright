import unicodedata as ud
from collections import Counter
from pathlib import Path

from . import display_source as prod
from . import punctuation as run26
from .unicode import CONT, View, boundaries, identity, interior, terminal

s = prod.sound
lay = prod.lay
boot = lay.boot21
g = boot.g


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
    return (
        p not in boundaries(t)
        and (not t[p - 1].isspace())
        and (not t[p].isspace())
        and (t[p - 1].isalnum() and t[p].isalnum() or interior(t, p - 1) or interior(t, p))
    )


def generic(g, diag):
    before = g.read

    def read(p):
        d = before(p)
        if p.parent == Path("source"):
            diag.append(dict(kind="literal", changes=dict(evidence(d))))
        return d

    g.read = read
    init = g.Source.__init__

    def source(x, w):
        init(x, w)
        x.legal = set(View(x.text).slots.values()) | x.turns
        x.stats["legal"] = len(x.legal)

    g.Source.__init__ = source


def run(w, dest):
    from . import alignment as correction41
    from .profile import D as P

    run26.D = P / "scores"
    root = P / dest
    assert root.resolve().is_relative_to(P) and (not (root / "local/sound/03" / w).exists())
    diag = []
    lay.W = [w]
    generic(g, diag)
    before = s.run

    def activate(*a, **kw):
        s.run = before
        correction41.install_audio(boot, s, diag)
        prod.bundle28.install("stack", lay, s, boot, diag)
        return s.run(*a, **kw)

    s.run = activate
    lay.render = lambda *a, **k: dict(checks=0, rows=0)
    run26.run(w, "local", root)
    s.store(root / "diag" / (w + ".json"), diag)
