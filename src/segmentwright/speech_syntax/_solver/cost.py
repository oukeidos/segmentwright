"""Price every break individually before pruning the display graph."""

import numpy as np

from .capacity import DisplayCapacityError
from .joint import Joint

VARIANTS = ("base", "repair", "rank")


def correction(suspects, b):
    return 3000000 * (len(suspects) - int(b in suspects))


def terms(r, left_index, end, b):
    x = r.x
    a, z = r.top[left_index, end][-2:]
    split = [(left_index, b), (b, end)] if b else [(left_index, end)]
    lines = sum(r.line[seg] for seg in split)
    lead = max(0, r.time_support[b][0] - a) if b else 0
    layout = 60000 + 150000 * int(2 * b - left_index - end > 8) if b else 0
    layout += 1800 * max(0, lead - 200) if b in x.turns else 450 * max(0, lead - 1600)
    sites = [p for p in range(left_index + 1, end) if p not in x.turns]
    suspects = {p for p in sites if p in x.suspect}
    pause = sum(
        450 * max(0, r.time_support[p][0] - a - 1600) + min(4500, x.Z[p]["q"]) * 500
        for p in sites
        if p in x.hard or p in suspects or x.Z[p]["q"] >= 350
    )
    return dict(
        lines=lines,
        layout=layout,
        screen=480000,
        pause=pause,
        hard=sum(1800000 for p in sites if p in x.hard),
        duration=5000 * max(0, z - a - 6700),
        suspect=correction(suspects, b),
    )


def arc(r, left_index, end, b):
    a, z = r.top[left_index, end][-2:]
    return (sum(terms(r, left_index, end, b).values()), left_index, end, b, a, z)


def build(self):
    variant = getattr(self, "variant", "repair")
    if variant not in VARIANTS:
        raise ValueError(variant)
    x, w, pts = (self.x, self.w, self.points)
    line = self.line = {}
    self.allcost = {}
    self.top = {}
    for j, r in enumerate(pts[1:], 1):
        for i in range(j - 1, -1, -1):
            left_index = pts[i]
            if r - left_index > w or any(p in x.turns for p in range(left_index + 1, r)):
                break
            if not x.text[left_index:r].strip():
                continue
            c = x.graph.get((left_index, r)) + (
                1150000 if self.cuts.get(r, 0) >= 2 and r not in x.turns else 0
            )
            if r - left_index <= 1 and left_index not in x.turns and (r not in x.turns):
                c += 850000
            line[left_index, r] = c
    for j, r in enumerate(pts[1:], 1):
        options = []
        for i in range(j - 1, -1, -1):
            left_index = pts[i]
            if r - left_index > self.max_chars:
                break
            breaks = [p for p in range(left_index + 1, r) if p in x.turns]
            if len(breaks) >= self.h:
                break
            a = min(
                (a for a, b, v in self.time_support[left_index:r] if v), default=x.T[left_index][0]
            )
            z = max((b for a, b, v in self.time_support[left_index:r] if v), default=x.T[r - 1][1])
            if z - a > max(9600, self.max_ms) and r - left_index > 2 and options:
                break
            shapes = []
            if (left_index, r) in line:
                shapes.append((line[left_index, r], 0))
            if self.h == 2:
                for p in breaks or pts[i + 1 : j]:
                    if (left_index, p) not in line or (p, r) not in line:
                        continue
                    if breaks and max(p - left_index, r - p) > w - 2:
                        continue
                    lead = max(0, self.time_support[p][0] - a)
                    k = 60000 + 150000 * int(p - left_index - (r - p) > 8)
                    k += 1800 * max(0, lead - 200) if breaks else 450 * max(0, lead - 1600)
                    shapes.append((line[left_index, p] + line[p, r] + k, p))
            if not shapes:
                continue
            self.stats["row_variants"] += len(shapes)
            common = 480000 + 5000 * max(0, z - a - 6700)
            suspects = set()
            for p in range(left_index + 1, r):
                if p in x.turns:
                    continue
                if p in x.hard or p in x.suspect or x.Z[p]["q"] >= 350:
                    common += (
                        450 * max(0, self.time_support[p][0] - a - 1600)
                        + min(4500, x.Z[p]["q"]) * 500
                    )
                    if p in x.suspect:
                        suspects.add(p)
                    if p in x.hard:
                        common += 1800000
            if variant == "rank" and suspects:
                shapes.sort(key=lambda k: (k[0] + correction(suspects, k[1]), k[1]))
            else:
                shapes.sort()
            self.allcost[left_index, r] = shapes
            cost, b = shapes[0]
            first = (cost + common + correction(suspects, b), left_index, r, b, a, z)
            self.top[left_index, r] = first
            options.append(first)
            if len(shapes) > 1:
                cost2, b2 = shapes[1]
                fee = correction(suspects, b if variant == "base" else b2)
                self.spare[r].append((cost2 + common + fee, left_index, r, b2, a, z))
        if not options:
            raise DisplayCapacityError(f"No usable {self.dim} screen ending at character {r}")
        top = sorted(options, key=lambda e: (e[0] / (e[2] - e[1]), e[1]))
        keep = list(
            dict.fromkeys(
                top[:4]
                + [options[0], options[-1]]
                + [e for e in options if e[1] in x.turns or e[1] in x.hard or (not e[1])]
            )
        )
        self.graph[r] = keep
        self.spare[r].extend(e for e in options if e not in keep)
        self.stats.update(initial_edges=len(keep), proposed=len(options))
        for e in self.spare[r]:
            for k in {r, e[1], e[3]} - {0, x.N}:
                self.by[k].append(e)


class FixedJoint(Joint):
    build = build
    expand = Joint.expand

    def __init__(self, x, dim=None, mode="multi", variant="repair"):
        self.variant = variant
        self.detail = []
        self.track = []
        self.flags0 = np.array([2 * int(i in x.turns) for i in range(x.N + 1)], dtype="i8")
        Joint.__init__(self, x, dim, mode)
        self.tim = np.array([a[0] for a in self.time_support] + [x.D], dtype="i8")
        self.initials = {k: list(z) for k, z in self.graph.items()}

    def fullar(self, level="all"):
        out = []
        for (left_index, r), shapes in self.allcost.items():
            v, _, _, b, a, z = self.top[left_index, r]
            cost = shapes[0][0]
            for k, (cc, p) in enumerate(shapes):
                if k > 0 and level == "first" or (k > 1 and level == "spare"):
                    break
                delta = 0 if k == 1 and self.variant == "base" else self.penalty(b, p)
                out.append((v + cc - cost + delta, left_index, r, p, a, z))
        return np.array(out, dtype="i8")
