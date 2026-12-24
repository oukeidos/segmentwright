from .capacity import DisplayCapacityError
from .cost import VARIANTS, correction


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
            if r - left_index > w or any(
                p in x.turns or p in x.split21 for p in range(left_index + 1, r)
            ):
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
