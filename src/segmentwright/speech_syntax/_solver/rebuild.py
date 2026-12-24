from . import review as evidence20
from . import split_graph as split21
from .alternatives import Research20
from .capacity import fallback


class Screen(Research20):
    def build(self):
        # Overlong words need identical grapheme-safe emergency cuts during
        # initial layout and later reconstruction in the syntax worker.
        width = min(self.w, self.max_chars)
        extra = fallback(self.x.text, self.points, width, self.x.scores)
        if extra:
            self.points = sorted(set(self.points) | extra)
            self.cuts.update({p: 3 for p in extra})
        self.extra_display_points = extra
        if self.x.split21:
            return split21.build(self)
        return super().build()


class Sound(evidence20.Acoustic):
    def _owner(self, a):
        if a["i"] in self.blocked21:
            a["status"] = "adjudicated21"
            return
        super()._owner(a)

    def _retime(self, a):
        if a["i"] in self.x.split21:
            a["status"] = "provisional21"
            return
        super()._retime(a)

    blocked21 = frozenset()


def enforce(x, k):
    if not x.split21:
        return
    alt = x.ac[k]["alt"]
    alt["paths"] = [(loss, tuple(sorted(set(pins) | x.split21))) for loss, pins in alt["paths"]]
    tl = x.ac[k]["timeline"]
    spans = tl["spans"]
    for p in sorted(x.split21):
        t = next((i for i, a in enumerate(spans) if a["end"] >= p))
        cur = spans[t]
        right = dict(
            at=p,
            kind="review",
            evidence=["relation-pending"],
            options=list(range(len(alt["paths"]))),
        )
        if cur["end"] == p:
            cur.update(right=right, relation="undetermined")
            continue
        i = cur["start"]
        assert i < p
        lo = spans[t - 1]["edge_ms"][1] if t else 0
        hi = cur["edge_ms"][0]
        a, b = x.bounds(p)
        a = max(lo, min(hi, a))
        b = max(a, min(hi, b))
        spans.insert(
            t,
            dict(
                start=i,
                end=p,
                text=x.text[i:p],
                edge_ms=[a, b],
                relation="undetermined",
                right=right,
            ),
        )
        cur.update(start=p, text=x.text[p : cur["end"]])


def bill(a, t, op):
    pos = len(a.log) + 1
    p = t["site"]
    a.depth[pos] = 1
    assert 0 <= t["steps"] <= 4096
    a.log.append(
        dict(
            credit=pos,
            site=p,
            op=op,
            parent=0,
            depth=1,
            steps=t["steps"],
            children=[],
            record=t,
            reserved=pos % 4 == 0,
        )
    )
