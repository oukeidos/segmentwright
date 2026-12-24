"""Allocate part of the search budget to disputed turns and speech onsets."""

import gzip
import pickle
from collections import Counter
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Proposal:
    p: int
    reason: str
    prior: tuple
    shapes: tuple
    onset: int | None = None

    @property
    def rank(self):
        return (
            0 if self.reason == "unmarked" else 1 if self.onset is not None else 2,
            self.prior[0].s - self.onset if self.onset is not None else 0,
            self.p,
            self.shapes,
        )


def generate(x, prior):
    from . import onsets as clock
    from . import pauses as phrase

    for q in phrase.actions(x, prior, ["unmarked", "paired"]):
        yield Proposal(q["p"], q["mode"], tuple(q["prior"]), tuple(q["shapes"]))
    for p, op, t in clock.choose(clock.evidence(x, ["onset", "window"]), prior, x):
        c = next(c for c in prior if c.l < p < c.r)
        yield Proposal(p, op, (c,), ((c.l, p, 0), (p, c.r, 0)), t)


def fund(r, prior, proposals, reversed_order=False):
    ranked = sorted(proposals, key=lambda q: q.rank, reverse=reversed_order)
    funded = []
    for q in ranked:
        if not all(s in r.ids for s in q.shapes):
            continue
        if any(set(q.prior) & set(t.prior) for t in funded):
            continue
        funded.append(q)
        if len(funded) == 2:
            break
    return funded


def ticket(r, prior, offers, number):
    added = set()
    bundles = []

    def reserve(seq):
        if seq in r.packs or seq in bundles:
            return
        new = {n for n in seq if n >= len(r.active) and n not in r.fresh}
        if len(bundles) >= 4 or len(added | new) > 4:
            return
        added.update(new)
        bundles.append(seq)

    for q in offers:
        reserve(tuple(r.ids[s] for s in q.shapes))
    steps = 2 * len(offers)
    demand = Counter()
    by_shape = {(c.l, c.r, c.b): q for q in offers for c in q.prior}
    for seq in r.packs:
        if steps + len(seq) + 12 > 4096:
            break
        steps += len(seq)
        for j, n in enumerate(seq):
            q = by_shape.get(tuple(r.arr[n][1:4]))
            if q is None:
                continue
            if j and r.arr[n][1] == q.prior[0].l:
                demand[seq[j - 1]] += 1
            if j + 1 < len(seq) and r.arr[n][2] == q.prior[-1].r:
                demand[seq[j + 1]] += 1
    for n in sorted(demand, key=lambda n: (-demand[n], n)):
        if n >= len(r.active):
            reserve((n,))
        if len(bundles) == 4:
            break
    for delta in [-1, 1, -2, 2]:
        for q in offers:
            z = prior.index(q.prior[0 if delta < 0 else -1]) + delta
            if not 0 <= z < len(prior):
                continue
            c = prior[z]
            n = r.ids.get((c.l, c.r, c.b))
            steps += 1
            if n is not None and n >= len(r.active):
                reserve((n,))
    rec = dict(
        credit=number,
        site=offers[0].p,
        op="layout43",
        stage=3,
        depth=1,
        parent=0,
        reserved=False,
        steps=steps,
        children=[dict(id=n, arc=r.arr[n], status="path") for n in sorted(added)],
        packs=[[s] for s in bundles],
    )
    return rec


def alternative(r, path, q, charge):
    from . import edges as scoped33
    from . import selection as selection20
    from . import timing as clock27

    if not all(s in r.ids for s in q.shapes) or q.prior[0] not in path:
        return
    i = path.index(q.prior[0])
    j = i + len(q.prior)
    if path[i:j] != q.prior:
        return
    n, m = [r.ids[s] for s in q.shapes]
    left_index, h = r.x.bounds(q.p)
    if left_index is None or h is None:
        return
    start, end = (path[i].s, path[j - 1].e)
    feasible = []
    for a, b in clock27.times(r, r.arr[n], 0 if not i else path[i - 1].e):
        if charge[0] >= 4096:
            return
        charge[0] += 1
        if a != start:
            continue
        for u, v in clock27.times(r, r.arr[m], b):
            if charge[0] >= 4096:
                return
            charge[0] += 1
            if min(b - a, v - u) < 1000 or u < b:
                continue
            if q.onset is None:
                if v != end:
                    continue
                rank = (
                    max(0, left_index - b) + max(0, u - h),
                    abs(b - (left_index + 240)) + abs(u - (h - 120)),
                )
            else:
                if v < end or v - end > 120 or abs(u - q.onset) > 160 or (b > q.onset + 160):
                    continue
                if v != end and (j == len(path) or path[j].s - v < 1000):
                    continue
                rank = (abs(v - end), abs(u - q.onset))
            first, second = q.shapes
            new = (
                path[:i]
                + (scoped33.C(*first[:2], a, b, first[2]), scoped33.C(*second[:2], u, v, second[2]))
                + path[j:]
            )
            feasible.append((rank, new))
    for _rank, trial in sorted(feasible):
        if not r.x.turns | r.x.split21 <= scoped33.edges(trial):
            continue
        if scoped33.lay.risk._valid(r.x, trial, r.dim):
            continue
        ids = scoped33.pack(r, trial)
        if ids is None:
            continue
        offer = selection20.price(r, trial)
        if offer:
            offer.update(via=ids, ids=[r.packs[i] for i in ids])
            return offer


def install(z, w, ledger, b):
    from . import selection as selection20

    lay = z.pl.lay
    after, decide, until = (lay.after, lay.decide, lay.Screen.until)
    prior = []
    funded = []
    receipts = []
    note = dict(status="no-entry")
    ledger.append(note)

    def observe(r, k, *a):
        result = decide(r, k, *a)
        if k == 1:
            prior.extend(result[0]["path"])
        return result

    def pay(r, limit, deadline):
        if not prior or len(r.log) * 2 != limit or limit < 4:
            return until(r, limit, deadline)
        x = pickle.loads(gzip.decompress((z.v.src36 / "sound/03" / w / "3.bin.gz").read_bytes()))
        proposals = list(generate(x, prior))
        chosen = fund(r, prior, proposals, "lastfirst" in b)
        note.update(generated=[asdict(t) for t in proposals], status="no-opportunity")
        if not chosen:
            return until(r, limit, deadline)
        until(r, limit - 2, deadline)
        skip = r.next()
        if skip.op == "time":
            return until(r, limit, deadline)
        funded.extend(chosen)
        t = ticket(r, prior, funded, limit - 1)
        for (seq,) in t["packs"]:
            receipts.append(tuple(tuple(r.arr[i][1:4]) for i in seq))
        r.log.append(t)
        r.depth[limit - 1] = 1
        r.tally["checked"] += t["steps"]
        note.update(
            status="funded", skipped=skip._asdict(), credit=limit - 1, funded=[q.p for q in funded]
        )
        until(r, limit, deadline)
        assert len(r.log) == limit and r.log[-1]["op"] == "time"

    def select(*args):
        r, idx, info, res = after(*args)
        if not funded:
            return (r, idx, info, res)
        win = res[0]
        t = r.log[note["credit"] - 1]
        for seq in receipts:
            if all(shape in r.ids for shape in seq):
                r.packs.setdefault(tuple(r.ids[shape] for shape in seq), note["credit"])
        charge = [t["steps"]]
        choices = [((), win)]
        for q in sorted(funded, key=lambda y: y.rank):
            for active, old in choices.copy():
                trial = alternative(r, tuple(old["path"]), q, charge)
                if trial is not None:
                    choices.append((active + (q,), trial))
        r.tally["checked"] += charge[0] - t["steps"]
        t["steps"] = charge[0]

        def objective(entry):
            active, c = entry
            if "lowprice" in b:
                return (c["joint"],)
            return (
                sum(q not in active for q in funded if q.reason == "unmarked"),
                sum(
                    q.onset - q.prior[0].s
                    for q in funded
                    if q.onset is not None and q not in active
                ),
                sum(q not in active for q in funded if q.reason == "paired"),
                c["joint"],
            )

        chosen = min(choices, key=objective)
        note.update(
            status="evaluated",
            paths=[([a.p for a in v], objective((v, c)), c["joint"]) for v, c in choices],
            selected=[a.p for a in chosen[0]],
        )
        alt = info["alternatives"] + [c for _, c in choices[1:]]
        if not chosen[0]:
            return (r, idx, dict(info, alternatives=alt), res)
        best = chosen[1]
        info = dict(
            info,
            alternatives=alt,
            selected=next((i for i, c in enumerate(alt) if c is best)),
            path=best["path"],
            cost=best["joint"],
        )
        return (r, idx, info, (best, selection20.lockpoints(r, best), *res[2:]))

    lay.after, lay.decide = (select, observe)
    lay.Screen.until = pay
