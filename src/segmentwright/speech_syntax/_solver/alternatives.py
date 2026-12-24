from collections import Counter, defaultdict

from . import joint as j
from .expansion import trial
from .graph import Request
from .plan import INF
from .search import inner, kind, rects
from .windows import request

Original = trial("one")


def transfers(old, r):
    for name in ["log", "depth", "visits", "order", "used", "tally", "visited", "wait"]:
        setattr(r, name, getattr(old, name))
    r.live = {q: t for q, t in old.live.items() if q.site in r.points}
    for q in r.initial:
        r.add(Request(**q))
    r.remaining = old.remaining.intersection(r.points)
    r.extra = old.extra.intersection(r.points)
    emptied = shifts = 0
    for row, credit in old.packs.items():
        new = tuple(r.ids.get(old.arr[i][1:4]) for i in row)
        if None in new:
            emptied += 1
            continue
        r.packs[new] = credit
        if new != row:
            shifts += 1
        r.fresh.update(i for i in new if i >= len(r.active))
    return dict(kept=len(r.packs), emptied=emptied, reindexed=shifts)


class Research20(Original):
    def __init__(self, x, dim, arm):
        super().__init__(x, dim, "K")
        self.arm20 = arm
        self.visited = Counter()
        self.wait = {}
        self.risk = {}
        self.limit20 = None
        self.changed20 = False

    def prepare20(self, k, risks, cap):
        self.resume.clear()
        self.adapt = k > 0 and self.arm20 != "K"
        self.more = self.adapt and self.arm20 != "S"
        self.risk = {}
        self.limit20 = cap
        self.init_stage(k)
        if not self.adapt:
            return
        for p, a in sorted(risks.items()):
            for i in {p, *(a.get("pair") or [])[:1]}:
                if i in self.cuts and (i not in self.risk or a["tier"] > self.risk[i]["tier"]):
                    self.risk[i] = a
        for p, v in sorted(self.risk.items()):
            self.wait.setdefault(p, len(self.log))
            if not self.more or (self.visited[p] >= 2 and (not self.changed20)):
                continue
            if not any(z.site == p and z.op != "time" and self.valid(z) for z in self.live):
                self.add(
                    Request(p, "alternate", min(3, v["tier"] + 1), 2, True, 0, True, 20000 + k)
                )

    def valid(self, q):
        if q.op != "time" and self.limit20 is not None and (self.tally["checked"] >= self.limit20):
            return False
        return super().valid(q)

    def next(self):
        orig = super().next()
        pos = len(self.log) % 4
        if not orig or not self.adapt or orig.op == "time" or (pos >= 2):
            return orig

        def priority(q):
            p = q.site
            v = self.risk[p]
            return (
                -v["tier"],
                not v.get("new", False),
                self.visited[p],
                self.wait[p],
                -q.risk * q.value,
                p,
                q.op,
                q.parent,
                q.skip,
            )

        pool = [q for q in self.live if q.op != "time" and q.site in self.risk and self.valid(q)]
        if pos == 0:
            pool = [q for q in pool if not self.visited[q.site]]
        else:
            pool = [
                q for q in pool if self.risk[q.site].get("new") or self.risk[q.site]["tier"] >= 2
            ]
            if orig.risk == 3 and (not any(self.risk[q.site]["tier"] == 3 for q in pool)):
                return orig
        return min(pool, key=priority, default=orig)

    def targets20(self, p):
        targets = [(p, 0)] + [(p, k) for k in self.pairs.get(p, ())]
        v = self.risk.get(p)
        if not v:
            return targets
        m = v.get("pair") or ()
        if m and 0 < m[0] < m[1] < self.x.N and (m[0] <= p <= m[1]):
            targets.append(tuple(m))
        elif v.get("kind") in ("cut", "mixed"):
            left_index = v.get("left", p)
            u = v.get("right", p)
            if 0 < left_index < p < u < self.x.N and u - left_index <= self.w:
                targets.append((left_index, u))
        return list(dict.fromkeys(targets))

    def choose20(self, p, al, spec, log):
        risk = self.risk.get(p, {})
        is_reply = bool(risk.get("pair")) or p in self.pairs
        used = set()
        added = set()
        chosen = []
        partial = False

        def category(t):
            h, left_index, r, i, end, cur, old = spec[t[8]]
            cl = t[9]
            if end and is_reply:
                left, right = (cl & 3, cl >> 2 & 3)
                if cl & 16:
                    return "internal"
                return ("whole", "before", "after", "solo")[int(bool(right)) + 2 * int(bool(left))]
            if risk.get("kind") in ("cut", "mixed"):
                lo = risk.get("left", p - 1)
                hi = risk.get("right", p + 1)
                pts = {z for n in t[7] for z in self.arr[n][2:4] if z}
                if (
                    p not in pts
                    and left_index <= lo
                    and (r >= hi)
                    and (not any(lo < z < hi for z in pts))
                ):
                    return "protect"
                if p not in pts:
                    return "join"
            return "legacy"

        records = [(t, category(t)) for t in sorted(al, key=lambda z: z[1:])]

        def take(t, cat):
            nonlocal partial
            _, prior, delta, total, h, left_index, r, ids, a, cls = t
            if ids in self.packs or len(chosen) >= 4:
                return False
            need = {i for i in ids if i >= len(self.active)} - self.fresh - added
            if len(need | added) > 4:
                partial = True
                return False
            added.update(need)
            used.add(cls)
            self.packs[ids] = len(self.log)
            for eng in self.plans:
                eng.register(ids)
            chosen.append((ids, a, cls, delta, total))
            log["classes"].append(cat)
            return True

        log["classes"] = []
        log["offers"] = dict(Counter((cat for t, cat in records)))
        for cat in ("solo", "after", "before", "protect", "join"):
            for t, c in records:
                if c == cat and take(t, c):
                    break
        for repeat in [False, True]:
            for t, c in records:
                if len(chosen) == 4:
                    break
                if repeat or t[9] not in used:
                    take(t, c)
        return (chosen, added, partial)

    def expand(self, q, log):
        if self.adapt:
            v = self.risk.get(q.site)
            if v:
                log["alert"] = v["why"]
                log["tier"] = v["tier"]
        if q.op != "time":
            self.visited[q.site] += 1
            self.cap = (
                4096 if self.limit20 is None else min(4096, self.limit20 - self.tally["checked"])
            )
            assert self.cap > 0
        if self.more and q.op != "time" and (q.site in self.risk or q.site in self.pairs):
            return self.multi20(q, log)
        return super().expand(q, log)

    def multi20(self, q, log):
        p = q.site
        idx = len(self.log)
        x = self.x
        log["stage"] = self.level
        if q.op == "time":
            j.Joint.expand(self, q, log)
            return
        self.seen.add((self.epoch, p))
        self.remaining.discard(p)
        targets = self.targets20(p)
        windows = defaultdict(list)
        for h, ids in enumerate(self.temp):
            for key, current in rects(self, ids, targets):
                windows[key].append((h, current))
        tasks = []
        spec = []
        guards = {}
        for key, sets in sorted(windows.items()):
            left_index, r, i, y = key
            for h, cur in sets:
                tok = (
                    h,
                    key,
                    cur,
                    tuple(v for v in self.x.alternatives["paths"][h][1] if left_index < v < r),
                    tuple(v for v in self.roles if left_index < v < r),
                )
                cs = self.resume.get(tok, {})
                guards[len(spec)] = tok
                tasks.append((h, len(spec), left_index, r, i, y, self.width, cur, cs))
                spec.append((h, left_index, r, i, y, cur, kind([self.arr[v] for v in cur], i, y)))
        response, (used, prep) = request(self.plans, tasks, self.cap)
        logs = []
        al = []
        incomplete = False
        for a, cls, tested, made, dead, pruned, advanced, left, base, top, bp, ids, ans in response:
            h, left_index, r, i, y, cur, old = spec[a]
            tok = guards[a]
            if left:
                self.resume.setdefault(tok, {})[cls] = advanced + tested
                incomplete = True
            elif tok in self.resume:
                self.resume[tok].pop(cls, None)
            assert not top or kind([self.arr[v] for v in top], i, y) == cls
            logs.append(
                (a, cls, tested, made, dead, pruned, advanced, left, base, top, bp, ids, ans)
            )
            if ids and base < INF:
                assert kind([self.arr[v] for v in ids], i, y) == cls
                delta = ans[0] - base
                total = ans[0] + 450000 * self.x.alternatives["paths"][h][0]
                al.append(
                    (
                        0 if y and inner(cls) else 1,
                        cls == old,
                        delta,
                        total,
                        h,
                        left_index,
                        r,
                        tuple(ids),
                        a,
                        cls,
                    )
                )
        selected, added, blocked = self.choose20(p, al, spec, log)
        incomplete = incomplete or blocked
        self.fresh.update(added)
        self.investigations.append((idx, spec, logs))
        self.tally.update(
            prep=prep,
            checked=used,
            completed=sum(a[3] for a in logs),
            windows=len(windows),
            lanes=len(logs),
            open_lanes=sum(bool(a[7]) for a in logs),
            budget_hit=used == self.cap,
            paired_requested=len(targets) > 1,
            paired_proposed=any(z[0] == 0 for z in al),
            paired_opened=any(inner(b[2]) for b in selected),
        )
        log.update(
            steps=used,
            prep=prep,
            windows=len(windows),
            opportunity=len(al),
            partial=incomplete,
            targets=targets,
            packs=selected,
            children=[dict(status="path", arc=self.arr[i], id=i) for i in sorted(added)],
        )
        if self.mode == "batch" or getattr(self, "script", False):
            return
        if self.depth[idx] >= 4:
            return
        if incomplete and self.visits[p] < 2:
            self.remaining.add(p)
            self.add(Request(p, "alternate", q.risk, q.value, False, idx, True, idx))
        for m, (ids, a, cls, _, _) in enumerate(selected):
            edges = [self.arr[n] for n in ids]
            old = [self.arr[n] for n in spec[a][5]]
            changed = set(u for e in edges for u in e[2:4]) ^ set(u for e in old for u in e[2:4])
            candidates = {
                t
                for t in changed
                if 0 < t < x.N
                and (t in x.conflict or t in x.suspect or t in x.hard or (self.cuts.get(t, 0) >= 2))
            }
            if spec[a][4] and (not inner(cls)):
                candidates.add(spec[a][4])
            for site in sorted(candidates):
                if site != p and self.visits[site] < 2:
                    self.add(Request(site, "alternate", q.risk, 2, True, idx, m > 0))
