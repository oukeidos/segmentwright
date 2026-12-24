from collections import Counter, defaultdict

from .cue import C
from .graph import Queue, Request


def acoustic_paths(x, roles):
    candidates = defaultdict(list)
    for e in x.events:
        for v in e["alternatives"]:
            p = v["i"]
            if p in x.legal and p not in x.turns and (not v["foreign"]):
                candidates[p].append((e, v))
    sites = set(roles) | set(candidates) | x.hard | x.suspect
    paths = [(0, ())]
    detail = {}
    for p in sorted(sites - x.turns):
        if p not in x.legal:
            continue
        z = x.Z[p]
        gap = min(z["q"], max(0, z["g"]))
        speaker = p in x.suspect
        obs = candidates.get(p, [])
        proof = {
            e["id"] for e, v in obs if v["reliable"] and (p in e["both"] or e["silent"] >= 450)
        }
        score = (
            3 * int(speaker)
            + 2 * int(p in roles)
            + min(4, gap // 300)
            + int(bool(proof))
            - 2 * int(bool(x.join.get(p)))
            - 2
        )
        alternatives = []
        for loss, path in paths:
            alternatives.append((loss + max(0, score), path))
            if path and (
                set(detail[path[-1]]["proof"]) & proof
                or (p - path[-1] <= 1 and (not speaker) and (gap < 450))
            ):
                continue
            alternatives.append((loss + max(0, -score), path + (p,)))
        paths = sorted(alternatives)[:4]
        detail[p] = dict(margin=score, proof=sorted(proof))
    chosen = set(paths[0][1])
    spans = []
    prev = 0
    ms = 0
    for p in sorted(chosen | x.turns | {x.N}):
        if p == x.N:
            a = b = x.D
            kind = "end"
            reason = []
        elif p in x.turns:
            a, b = x.raw["turns"][str(p)]
            kind = "turn"
            reason = ["confirmed"]
        else:
            a, b = x.bounds(p)
            kind = "review" if p in x.suspect else "pause"
            reason = detail[p]["proof"]
        if kind in ("pause", "review"):
            future = min((x.raw["turns"][str(i)][0] for i in x.turns if i > p), default=x.D)
            a = min(future, max(ms, a))
            b = min(future, max(a, b))
        assert ms <= a <= b <= x.D
        spans.append(
            dict(
                start=prev,
                end=p,
                text=x.text[prev:p],
                edge_ms=[a, b],
                right=dict(at=p, kind=kind, evidence=reason),
                relation={"turn": "switch", "end": "end"}.get(kind, "undetermined"),
            )
        )
        prev = p
        ms = b
    return (dict(pcm=x.raw["pcm"], spans=spans), dict(paths=paths, sites=detail))


class Joint(Queue):
    def __init__(self, x, dim, mode):
        from .capacity import DisplayCapacityError
        from .profile import profile

        super().__init__(mode)
        self.x = x
        layout = profile(x.w)
        self.dim = dim if dim is not None else layout.widths()[0]
        self.w, self.h = map(int, self.dim.split("x"))
        self.max_chars = self.w * self.h
        self.max_ms = layout.max_ms
        if layout.strict_cps:
            # Prune impossible screens before they can displace feasible alternatives.
            self.max_chars = min(self.max_chars, self.max_ms // layout.ms_per_char)
            if not self.max_chars:
                raise DisplayCapacityError(
                    "Strict CPS requires more than the maximum cue duration for one character"
                )
        self.base = None
        self.points = sorted(x.legal | x.turns | {0, x.N})
        self.graph = defaultdict(list)
        self.spare = defaultdict(list)
        self.rank = {}
        self.by = defaultdict(list)
        self.pins = set()
        self.cuts = {i: x.cut(i) for i in self.points if 0 < i < x.N}
        self.roles = {}
        self.price = {}
        self.history = []
        self.extra = set()
        self.stats = Counter()
        self.time_support = []
        for i, parts in enumerate(x.voice):
            if parts:
                self.time_support.append((parts[0][0], parts[-1][1], 2))
            elif i in x.defend:
                self.time_support.append((*x.defend[i], 1))
            else:
                self.time_support.append((*x.T[i], 0))
        self.build()
        for p in self.points[1:-1]:
            z = x.Z[p]
            if p in x.turns or p in x.suspect:
                r = 3
            elif (
                p in x.hard
                or max(z["g"], z["q"]) >= 350
                or (p in x.conflict and x.conflict[p] != "break")
            ):
                r = 2
            elif p in x.conflict or self.cuts[p] >= 2:
                r = 1
            else:
                continue
            self.add(
                Request(
                    p, "expand", r, 2 + int(p in x.conflict), p not in x.turns and p not in x.hard
                )
            )
            self.add(Request(p, "time", r, 2 + int(p in x.conflict), p not in x.hard))
        self.initial = [q._asdict() for q in self.live]

    def expand(self, q, log):
        p = q.site
        x = self.x
        idx = len(self.log)
        choices = []
        steps = 0
        if q.op == "time":
            self.extra.add(p)
            for e in self.graph[p][:4]:
                choices.append(dict(arc=e, status="clock", target=[e[-2], e[-1]]))
            steps = len(choices)
        else:
            records = self.by[p] if q.op != "alternate" else self.spare[p]
            for e in records:
                steps += 1
                if steps == 4096:
                    break
                v, left_index, r, b, a, z = e
                if e in self.graph[r] or z - a > max(30000, self.max_ms):
                    continue
                score = v + sum((y for i, y in self.price.items() if left_index < i < r and i != b))
                choices.append((score / (r - left_index), e))
            choices = [dict(arc=e, cost=cost, status="path") for cost, e in sorted(choices)[:4]]
            for child in choices:
                e = child["arc"]
                self.graph[e[2]].append(e)
        log.update(children=choices, steps=steps)
        if self.mode == "batch" or self.depth[idx] >= 4:
            return
        if q.op != "time":
            for k, ch in enumerate(choices):
                _, left_index, r, b, a, z = ch["arc"]
                other = left_index if r == p else r
                if (
                    other
                    and other < x.N
                    and (other in self.graph)
                    and self.spare.get(other)
                    and (self.visits[other] < 2)
                ):
                    self.add(Request(other, "alternate", q.risk, 2, q.novel, idx, k > 0))

    def next(self):
        t = []
        a = []
        for q in self.live:
            if self.valid(q):
                (t if q.op == "time" else a).append(q)
        if t and ((len(self.log) + 1) % 4 == 0 or not a):
            return min(t, key=lambda q: (-q.risk * q.value, q.site))
        if not a:
            return
        if self.mode != "batch" and len(self.log) % 4 == 2:
            branches = [q for q in a if q.parent and q.alt]
            if branches:
                a = branches
        return min(
            a,
            key=lambda q: (
                -q.risk * q.value,
                self.visits[q.site],
                self.live[q],
                q.site,
                q.op,
                q.parent,
            ),
        )

    def refresh(self, roles):
        self.roles = roles
        self.pins = set(self.x.alternatives["paths"][0][1])
        self.price = {p: 1800000 if p in roles else 900000 for p in self.pins}
        for p in sorted(roles):
            self.add(
                Request(
                    p,
                    "expand",
                    3 if p in self.x.suspect else 2,
                    2 + int(p in self.x.conflict),
                    False,
                )
            )


def ledger(x, roles):
    _, alternatives = acoustic_paths(x, roles)
    x.alternatives = alternatives
    indexes = defaultdict(list)
    for k, (_cost, positions) in enumerate(alternatives["paths"]):
        for p in positions:
            indexes[p].append(k)
    spans = []
    left = 0
    prev = 0
    for p in sorted(set(indexes) | x.turns | {x.N}):
        if p == x.N:
            a = b = x.D
            kind = "end"
            ids = []
        elif p in x.turns:
            a, b = x.raw["turns"][str(p)]
            kind = "turn"
            ids = ["confirmed"]
        else:
            kind = (
                "review"
                if p in x.suspect or len(indexes[p]) < len(alternatives["paths"])
                else "pause"
            )
            ids = alternatives["sites"][p]["proof"]
            a, b = x.bounds(p)
            hi = min((x.raw["turns"][str(i)][0] for i in x.turns if i > p), default=x.D)
            a = min(hi, max(prev, a))
            b = min(hi, max(a, b))
        spans.append(
            dict(
                start=left,
                end=p,
                text=x.text[left:p],
                edge_ms=[a, b],
                right=dict(at=p, kind=kind, evidence=ids, options=indexes.get(p, [])),
                relation={"turn": "switch", "end": "end"}.get(kind, "undetermined"),
            )
        )
        left = p
        prev = b
    return (dict(pcm=x.raw["pcm"], spans=spans), alternatives)


__all__ = ["C"]
