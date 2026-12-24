from collections import defaultdict

from . import joint as j
from . import search as s
from .graph import Request
from .plan import INF
from .search import inner, kind, rects
from .windows import request


def trial(mode):
    assert mode == "one"

    class Replay(s.Research):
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
                    spec.append(
                        (h, left_index, r, i, y, cur, kind([self.arr[v] for v in cur], i, y))
                    )
            response, (used, prep) = request(self.plans, tasks, self.cap)
            logs = []
            al = []
            incomplete = False
            for (
                a,
                cls,
                tested,
                made,
                dead,
                pruned,
                advanced,
                left,
                base,
                top,
                bp,
                ids,
                ans,
            ) in response:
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
            reserved = next(
                (
                    t
                    for t in sorted(al)
                    if t[0] == 0
                    and t[7] not in self.packs
                    and (len({n for n in t[7] if n >= len(self.active)} - self.fresh) <= budget)
                ),
                None,
            )
            ordered = sorted(al, key=lambda t: (t != reserved, t[1:]))
            for repeat in (False, True):
                for it in ordered:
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
                changed = set(u for e in edges for u in e[2:4]) ^ set(
                    u for e in old for u in e[2:4]
                )
                candidates = {
                    t
                    for t in changed
                    if 0 < t < x.N
                    and (
                        t in x.conflict
                        or t in x.suspect
                        or t in x.hard
                        or (self.cuts.get(t, 0) >= 2)
                    )
                }
                if spec[a][4] and (not inner(cls)):
                    candidates.add(spec[a][4])
                for site in sorted(candidates):
                    if site != p and self.visits[site] < 2:
                        self.add(Request(site, "alternate", q.risk, 2, True, idx, m > 0))

    return Replay
