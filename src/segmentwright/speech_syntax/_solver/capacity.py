import unicodedata as ud
from itertools import pairwise

from .unicode import units


class DisplayCapacityError(ValueError):
    pass


def fallback(t, points, width, inside=None):
    chosen = set()
    ends = [b for a, b in units(t)]
    assert set(points) - {0} <= set(ends)
    for i, j in pairwise(points):
        if j - i <= width:
            continue
        candidates = [p for p in ends if i < p <= j]
        best = {i: (0, 0, 0, 0, ())}
        for p in candidates:
            offers = []
            for q in range(max(i, p - width), p):
                if q not in best or not t[q:p].strip():
                    continue
                n, z, k, c, path = best[q]
                punctuation = p < j and (
                    ud.category(t[p]) in ("Po", "Pe", "Pf") or ud.category(t[p - 1]) in ("Ps", "Pi")
                )
                mid = bool(inside and p < j and inside.get(p, {}).get("inside"))
                offers.append(
                    (n + 1, z + int(punctuation), k + int(mid), c + (p - q) ** 2, path + (p,))
                )
            if offers:
                best[p] = min(offers)
        if j not in best:
            raise DisplayCapacityError((i, j, width))
        chosen.update(best[j][-1][:-1])
    return chosen


def install():
    from . import rebuild as rebuild21

    old = rebuild21.Screen.build

    def build(self):
        extra = fallback(self.x.text, self.points, self.w, self.x.scores)
        if extra:
            self.points = sorted(set(self.points) | extra)
            self.cuts.update({p: 3 for p in extra})
        self.extra_display_points = extra
        return old(self)

    rebuild21.Screen.build = build
