from collections import Counter, defaultdict

from . import joint as j
from .cost import FixedJoint
from .graph import Request, code, sha
from .plan import INF, indexed, newplan, path
from .stage import stage
from .windows import request


def rects(r, ids, targets):
    for i, j2 in targets:
        left_index = i - 1
        end = (j2 or i) + 1
        for n in [1] if len(ids) == 1 else range(2, min(r.width, len(ids)) + 1):
            for ix in range(len(ids) - n + 1):
                L = r.arr[ids[ix]][1]
                R = r.arr[ids[ix + n - 1]][2]
                if L > left_index:
                    break
                if R >= end:
                    yield ((L, R, i, j2), tuple(ids[ix : ix + n]))


def kind(arcs, i, j):

    def edge(p):
        return 2 if any(a[2] == p for a in arcs) else 1 if any(a[3] == p for a in arcs) else 0

    return edge(i) + (
        4 * edge(j) + 16 * int(any(i < t < j for a in arcs for t in a[2:4])) if j else 0
    )


def inner(c):
    return bool(c & 3 and c & 12 and (not c & 16))


class Research(FixedJoint):
    def __init__(self, x, dim, arm, cap=4096):
        super().__init__(x, dim, "batch" if arm == "Once" else "multi")
        indexed(self)
        self.width = 2 if arm == "W2" else 3
        self.arm = arm
        self.cap = cap
        self.packs = {}
        self.fresh = set()
        self.sources = {}
        self.tally = Counter()
        self.paths = []
        self.investigations = []
        self.seen = set()
        self.resume = {}
        self.remaining = set()
        self.pairs = defaultdict(list)
        self.level = 0
        self.origin = defaultdict(list)
        for i, k in x.zones:
            self.pairs[i].append(k)
        grade = {}
        for q in self.live:
            if q.op != "time":
                grade[q.site] = (q.risk, q.value)
        for i, ends in self.pairs.items():
            risk, val = max([grade.get(p, (2, 2)) for p in [i] + ends], key=lambda a: a[0] * a[1])
            self.add(Request(i, "expand", risk, val, True))
        self.initial = [q._asdict() for q in self.live]

    def valid(self, q):
        if q.op == "time":
            return q.site not in self.extra
        return q.site in self.remaining or (self.epoch, q.site) not in self.seen

    def init_stage(self, k):
        self.level = k + 1
        fixed = dict(self.live) if self.mode == "batch" else None
        self.refresh(stage(self.x, k))
        self.epoch = self.level
        if fixed is not None:
            self.live = fixed
        self.frozen = sorted(self.extra)
        self.plans = []
        self.temp = []
        self.temp_paths = []
        self.bounds = []
        for h, (_loss, ps) in enumerate(self.x.alternatives["paths"]):
            plan = newplan(self, ps, self.active, list(self.packs))
            plan, v, route = solve30(self, plan, h, ps)
            assert route
            self.plans.append(plan)
            self.temp.append([e[0] for e in route])
            self.temp_paths.append(path(self, route))
            self.bounds.append(v)
        self.epoch = sha(
            code(
                [
                    self.x.alternatives["paths"],
                    sorted(self.roles),
                    self.frozen,
                    self.temp,
                    list(self.packs),
                ]
            )
        )
        for p in sorted(self.remaining):
            self.add(Request(p, "alternate", 2, 2, False, skip=10000 + self.level))
        self.initial_work = len(self.log)

    def expand(self, q, log):
        p = q.site
        idx = len(self.log)
        x = self.x
        log["stage"] = self.level
        if q.op == "time":
            j.Joint.expand(self, q, log)
            return
        self.seen.add((self.epoch, p))
        self.remaining.discard(p)
        targets = [(p, 0)] + [(p, k) for k in self.pairs.get(p, ())]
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
        selected = []
        added = set()
        usedcls = set()
        budget = getattr(self, "quota", 4)
        for it in sorted(al):
            _, prior, delta, total, h, left_index, r, ids, a, cls = it
            self.origin[ids].append((idx, a, cls, delta))
        for repeat in (False, True):
            for it in sorted(al):
                _, prior, delta, total, h, left_index, r, ids, a, cls = it
                if len(selected) >= 4:
                    break
                if not repeat and cls in usedcls or ids in self.packs:
                    continue
                need = {n for n in ids if n >= len(self.active)} - self.fresh - added
                if len(added | need) > budget:
                    incomplete = True
                    continue
                usedcls.add(cls)
                added.update(need)
                self.packs[ids] = idx
                for eng in self.plans:
                    eng.register(ids)
                selected.append((ids, a, cls, delta, total))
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

    def finish(self, exact=False):
        x = self.x
        plans = self.plans
        self.plans = []
        counts = [sum(c) for c in zip(*(v.counters() for v in plans), strict=False)]
        del plans
        al = []
        ca = []
        for h, (loss, pins) in enumerate(x.alternatives["paths"]):
            eng = newplan(self, pins, self.active, list(self.packs))
            v, route = eng.solve(3, INF)
            assert route
            beamcost = v
            stats = eng.counters()
            exact_cost = None
            if exact or v > self.bounds[h]:
                dv, dr = eng.solve(0, min(v, self.bounds[h]))
                assert dr and dv <= min(v, self.bounds[h])
                exact_cost = dv
                if v > self.bounds[h]:
                    v, route = (dv, dr)
            children = list(self.packs)
            used = [
                k - len(self.active)
                for n, (_, _, _, k) in enumerate(route)
                if k >= len(self.active) and (n == 0 or route[n - 1][-1] != k)
            ]
            ids = [self.packs[children[k]] for k in used]
            y = path(self, route)
            al.append(
                dict(
                    idx=h,
                    acoustic=loss,
                    spans=pins,
                    path=y,
                    display=v,
                    joint=v + loss * 450000,
                    ids=ids,
                    via=[children[k] for k in used],
                    beam=beamcost,
                    exact=exact_cost,
                    connections=stats[0],
                    before=self.bounds[h],
                )
            )
            ca.append((al[-1]["joint"], loss, y, h))
        win = al[min(ca)[-1]]
        self.history.append(win["path"])
        res = dict(
            cost=win["joint"],
            path=win["path"],
            selected=win["idx"],
            alternatives=al,
            used=len(self.log),
            time_sites=sorted(self.extra),
            temp_time=self.frozen,
            counts=counts,
            packs=len(self.packs),
            new=len(self.fresh),
            stats=dict(self.tally),
            pre_paths=self.temp_paths,
        )
        self.paths.append(res)
        if self.mode == "batch" or getattr(self, "script", False):
            return res
        for v in al:

            def edges(cs):
                return {p for c in cs for p in (c.b, c.r) if 0 < p < x.N}

            changes = edges(v["path"]) ^ edges(self.temp_paths[v["idx"]])
            sites = set(v["spans"]) ^ set(win["spans"])
            for p in sorted(sites | changes | edges(v["path"])):
                if p in x.turns:
                    continue
                risk = 3 if p in sites else 2
                if (
                    risk == 2
                    and p not in x.conflict
                    and (self.cuts.get(p, 0) < 2)
                    and (p not in x.suspect)
                ):
                    continue
                parents = [
                    i
                    for i in v["ids"]
                    if self.depth[i] < 4 and abs(self.log[i - 1]["site"] - p) <= self.w * self.h
                ]
                parent = max(parents, default=0)
                if self.visits[p] < 2:
                    self.add(Request(p, "alternate", risk, 3, False, parent, v != win, self.level))
        return res


solve30 = None
