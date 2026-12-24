from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise

from . import graph as g
from . import joint as j


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def voiced(x, p):
    return all(t is not None and bool(x.voice[t]) for t in (x.left[p], x.right[p]))


def direct(x, p):
    a, b = x.bounds(p)
    return [f for f in x.flank.get(p, ()) if f[5] and abs(a - f[3]) < 480 and (abs(b - f[4]) < 480)]


def coherent(o):
    return (
        bool(o["indices"])
        and o["left"]
        and o["right"]
        and (not o["ambiguous"])
        and (o["a"] < o["b"])
    )


def pinned(t, i, r, turns):
    pins = t[1]
    return (
        (i in turns or i in pins)
        and (r in turns or r in pins)
        and (bisect_right(pins, i) == len(pins) or pins[bisect_right(pins, i)] >= r)
    )


def layer(x, roles, bonds, continuous):
    if not bonds and (not continuous):
        return j.ledger(x, roles)
    bysite = defaultdict(list)
    for e in x.events:
        for c in e["alternatives"]:
            p = c["i"]
            if p in x.legal and p not in x.turns and (not c["foreign"]):
                bysite[p].append((e, c))
    proof_by_pair = {}
    ends = defaultdict(list)
    for b in bonds:
        i, r = (b["i"], b["j"])
        proof_by_pair[i, r] = set(b["proof"])
        for p in (i, r):
            ends[p].append((i, r))
    sites = (set(roles) | set(bysite) | x.hard | x.suspect | set(ends)) - x.turns
    detail = {}
    paths = [(0, ())]
    for p in sorted(sites):
        if p not in x.legal:
            continue
        z = x.Z[p]
        gap = min(z["q"], max(0, z["g"]))
        speaker = p in x.suspect
        proof = {
            e["id"]
            for e, c in bysite[p]
            if c["reliable"] and (p in e["both"] or e["silent"] >= 450)
        }
        joined = bool(x.join.get(p)) and p not in ends
        score = (
            3 * int(speaker)
            + 2 * int(p in roles)
            + min(4, gap // 300)
            + int(bool(proof))
            - 2 * int(joined)
            - 2
        )
        if p in continuous:
            score = min(score, -1)
        options = []
        for loss, path in paths:
            options.append((loss + max(0, score), path))
            prev = path[-1] if path else -1
            paired = (prev, p) in proof_by_pair
            common = proof & set(detail[prev]["proof"]) if path else set()
            if (
                path
                and (not paired)
                and (common or (p - prev <= 1 and (not speaker) and (gap < 450)))
            ):
                continue
            fee = max(0, -score) + int(paired and bool(common) and (not proof - common))
            options.append((loss + fee, path + (p,)))
        detail[p] = dict(margin=score, proof=sorted(proof))
        ordered = sorted(options)
        saved = [ordered[0]]
        for a in bonds:
            i, r = (a["i"], a["j"])
            if not i <= p <= r:
                continue

            def intact(t, *, i=i, p=p, r=r):
                return (
                    (i in x.turns or i in t[1])
                    and (p < r or r in x.turns or r in t[1])
                    and (not any(i < e < r for e in t[1]))
                )

            for val in (True, False):
                found = next((t for t in ordered if intact(t) == val), None)
                if found and found not in saved and (len(saved) < 4):
                    saved.append(found)
        past = [a for a in bonds if a["j"] < p]
        if past and len(saved) < 4:

            def priority(t, *, past=past):
                return tuple(int(pinned(t, a["i"], a["j"], x.turns)) for a in past)

            for select in (max, min):
                cand = select(ordered, key=priority)
                if cand not in saved and len(saved) < 4:
                    saved.append(cand)
        paths = sorted(list(dict.fromkeys(saved + ordered))[:4])
    alt = dict(paths=paths, sites=detail)
    indexes = defaultdict(list)
    for h, (_, pins) in enumerate(paths):
        for p in pins:
            indexes[p].append(h)
    left = prev = 0
    spans = []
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
            kind = "review" if p in x.suspect or len(indexes[p]) < len(paths) else "pause"
            ids = sorted(
                set(detail[p]["proof"]).union(*(proof_by_pair[t] for t in ends.get(p, ())))
            )
            a, b = x.bounds(p)
            hi = min((x.raw["turns"][str(i)][0] for i in x.turns if i > p), default=x.D)
            a = min(hi, max(prev, a))
            b = min(hi, max(a, b))
        assert prev <= a <= b <= x.D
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
    x.alternatives = alt
    return (dict(pcm=x.raw["pcm"], spans=spans), alt)


class Acoustic(g.Speech):
    def __init__(self, x, arm):
        super().__init__(x, "multi")
        self.arm = arm
        self.enhanced = arm in ("A", "G", "N", "T")
        self.trace = []
        self.changed = False
        self.changes = []
        self.feedback = set()
        self.proposals = {}
        self.pending = {}
        self.bonds = []
        self.continuations = set()
        self.corrected = set()
        self.relations = {}
        self.round = 0
        x.same20 = set()
        x.pairs20 = set()
        self.orig = None
        self.pairs_changed = False

    def _index(self):
        x = self.x
        self.byspan = defaultdict(list)
        self.cross = defaultdict(list)
        self.at = defaultdict(list)
        self.clips = defaultdict(list)
        for o in x.obs.values():
            if not o["indices"] or o["ambiguous"]:
                continue
            ids = sorted(set(o["indices"]))
            for i in ids:
                self.at[i].append(o)
            left_index, r = (ids[0], ids[-1] + 1)
            if coherent(o) and (o["exact"] or o["full"]):
                self.byspan[left_index, r].append(o)
            for l0, r0 in pairwise(ids):
                if l0 + 1 == r0:
                    self.cross[r0].append(o)
        self.middle = defaultdict(list)
        for m in x.middle:
            if m["paired"] or m["separate"] or m["detached"]:
                self.middle[m["i"], m["j"]].append(m)
        for u in x.raw["support"]:
            for i in range(u["start"], u["end"]):
                self.clips[i].extend(u["support"])
        for inds, arr in x.raw["fixed_support"]:
            for i in inds:
                for _a, _b, parts, _key in arr:
                    self.clips[i].extend(parts)
        self.orig = (x.T, x.Z, x.voice, x.raw)
        x.T = list(x.T)
        x.Z = dict(x.Z)
        x.voice = list(x.voice)
        x.raw = {**x.raw, "turns": dict(x.raw["turns"])}

    def _ask(self, op, i, r, risk):
        key = (op, i, r)
        if key not in self.proposals:
            self.proposals[key] = dict(i=i, j=r, op=op, risk=risk, first=self.round)
            self.pending[key] = self.proposals[key]

    def _offer(self):
        x = self.x
        if self.orig is None:
            self._index()
        for (i, r), ms in self.middle.items():
            if i >= r or i not in x.legal or r not in x.legal or (i in x.turns and r in x.turns):
                continue
            if any(i < p < r for p in x.turns):
                continue
            sources = {x.obs[u]["src"] for m in ms for u in m["middle"] if u in x.obs}
            risk = (
                0
                if any(any(f[2] for f in direct(x, p)) and p not in x.turns for p in (i, r))
                else 1
                if len(sources) > 1 or any(m["paired"] or m["detached"] for m in ms)
                else 2
            )
            self._ask("bond", i, r, risk)
        for p in sorted(x.legal - x.turns):
            dd = direct(x, p)
            if dd:
                self._ask("owner", p, p, 0 if any(f[2] for f in dd) else 2)
            elif p in x.suspect and x.join.get(p):
                self._ask("owner", p, p, 1)
            a, b = (x.left[p], x.right[p])
            if a is None or b is None:
                continue
            z = x.Z[p]
            if z["g"] >= 600 or not x.voice[a] or (not x.voice[b]):
                cross = self.cross.get(p, [])
                mismatch = any(not overlap(o["a"], o["b"], *x.T[i]) for i in (a, b) for o in cross)
                if (
                    mismatch
                    or (z["g"] >= 600 and (cross or not voiced(x, p)))
                    or a in x.clash
                    or (b in x.clash)
                ):
                    self._ask("retime", p, p, 0 if mismatch and z["g"] >= 600 else 1)

    def _rank(self, a):
        i, r = (a["i"], a["j"])
        return (
            a["risk"],
            not bool(self.feedback.intersection((i, r))),
            self.visits[i] + (self.visits[r] if r != i else 0),
            a["first"],
            i,
            r,
            a["op"],
        )

    def next(self):
        if self.round < 2 or not self.enhanced:
            return super().next()
        if self.pending and (len(self.log) % 4 == 0 or not self.live):
            a = min(self.pending.values(), key=self._rank)
            i, r = (a["i"], a["j"])
            self.pending.pop((a["op"], i, r))
            q = g.Request(i, a["op"], 3 - a["risk"], 2, True, skip=r)
            self.add(q)
            return q
        return super().next()

    def expand(self, q, log):
        if q.op not in ("bond", "owner", "retime"):
            return super().expand(q, log)
        key = (q.op, q.site, q.skip)
        a = self.proposals[key]
        a.update(credit=log["credit"], feedback=bool(self.feedback.intersection((q.site, q.skip))))
        self.steps = 1
        getattr(self, "_" + q.op)(a)
        log.update(round=self.round, children=[a.copy()], steps=self.steps, leader=None)

    def _bond(self, a):
        x = self.x
        i, r = (a["i"], a["j"])
        a.update(status="no-ordered-support", proof=[], fixed=sorted({i, r} & x.turns))
        if len(a["fixed"]) == 2 or any(i < p < r for p in x.turns):
            return
        if {i, r} & x.same20:
            a.update(status="same-owner")
            return
        for m in self.middle[i, r]:
            u, v = m["raw"]
            left, right = m["adjacent"]
            if not 0 <= left <= u < v <= right <= x.D:
                continue
            mids = []
            sides = [[], []]
            for t in m["middle"]:
                o = x.obs[t]
                self.steps += 1
                if self.steps >= 4096:
                    a.update(status="cap")
                    return
                if coherent(o) and overlapping_origin(o, i, r, u, v):
                    mids.append(t)
            for side, ids in enumerate(m["flanks"]):
                for t in ids:
                    o = x.obs[t]
                    self.steps += 1
                    if self.steps >= 4096:
                        a.update(status="cap")
                        return
                    if o["ambiguous"] or not o["indices"]:
                        continue
                    if side == 0 and o["right"] and (max(o["indices"]) < i) and (o["b"] <= u):
                        sides[side].append(t)
                    if side == 1 and o["left"] and (min(o["indices"]) >= r) and (o["a"] >= v):
                        sides[side].append(t)
            if not mids or any(
                (not ids and p not in x.turns for p, ids in zip((i, r), sides, strict=False))
            ):
                continue
            raw_voice = any(
                (
                    overlap(u, v, left_index, z)
                    for idx in range(i, r)
                    for left_index, z in self.clips[idx]
                )
            )
            separate = any((overlap(u, v, left_index, z) for left_index, z in x.holes))
            if not raw_voice and (not separate) and (not m["paired"]) and (not m["separate"]):
                continue
            a.update(
                status="ordered",
                proof=sorted(set(mids)),
                flanks=sides,
                raw=[u, v],
                raw_voice=raw_voice,
                unassigned=separate,
                crossing=[sorted(x.join.get(p, ())) for p in (i, r)],
                groups=sorted({x.obs[t]["src"] for t in mids}),
            )
            self.bonds.append(a.copy())
            return

    def _owner(self, a):
        x = self.x
        p = a["i"]
        dd = direct(x, p)
        c = [
            e["id"]
            for e, o in self.ev[p]
            if e["M"]
            and e["D"]
            and o["reliable"]
            and (p in e["both"])
            and (not e["over"])
            and (not o["foreign"])
        ]
        reasons = {t for f in dd for t in f[:2]}
        ev = self.validate(p, True)
        self.steps += len(dd) + len(self.ev[p])
        a.update(proof=sorted(set(c) | reasons), check=ev, status="unknown")
        if p in x.turns or not voiced(x, p):
            return
        same = any(not f[2] for f in dd)
        diff = any(f[2] for f in dd)
        contiguous = any(o["src"] == "cohere" and o["full"] for o in self.cross.get(p, []))
        if same and (not diff) and contiguous and (not c):
            self.relations[p] = "same"
            a.update(status="same")
            return
        if (
            not dd
            and (not c)
            and (ev["status"] == "continuous")
            and contiguous
            and all(not f[-1] for f in x.flank.get(p, ()))
        ):
            self.continuations.add(p)
            a.update(status="indirect-only")
            return
        if not (
            diff
            and c
            and (not ev["counter"])
            and (not ev["cross"])
            and (ev["status"] == "distinct")
        ):
            return
        if not (ev["paired"] or len(dd) > 1) or any(abs(p - t) <= 2 for t in x.turns):
            return
        if any((e["over"] for e, o in self.ev[p] if e["M"])):
            return
        left_index, r = x.bounds(p)
        if not 0 <= left_index <= r <= x.D:
            return
        if any(
            k < p
            and x.raw["turns"][str(k)][1] > left_index
            or (k > p and x.raw["turns"][str(k)][0] < r)
            for k in x.turns
        ):
            return
        self.relations[p] = "switch"
        a.update(status="switch", edge=[left_index, r])

    def _retime(self, a):
        x = self.x
        p = a["i"]
        left_index = x.left[p]
        r = x.right[p]
        a.update(status="no-unique-attachment")
        if left_index is None or r is None or left_index in self.corrected or (r in self.corrected):
            return
        if r != left_index + 1 or any(t in x.turns for t in (left_index, p, r + 1)):
            return
        if any(f[2] for f in direct(x, p)):
            a["status"] = "channel-conflict"
            return
        records = []
        for o in self.at[left_index]:
            self.steps += 1
            if self.steps >= 4096:
                a["status"] = "cap"
                return
            if not coherent(o) or not (o["full"] or o["exact"]) or r not in o["indices"]:
                continue
            if any(
                left_index not in pl["indices"] or r not in pl["indices"] for pl in o["placements"]
            ):
                continue
            records.append(o)
        if not records:
            return
        win = g.union((o["a"], o["b"]) for o in records)
        a["windows"] = win
        a["proof"] = sorted(o["id"] for o in records)
        if len(win) != 1:
            a["status"] = "repeated-occurrence"
            return
        u, v = win[0]
        misses = [t for t in (left_index, r) if not overlap(u, v, *x.T[t])]
        if len(misses) != 1:
            return
        bad = misses[0]
        anchor = r if bad == left_index else left_index
        for o in self.at[bad]:
            self.steps += 1
            if self.steps >= 4096:
                a["status"] = "cap"
                return
            if coherent(o) and anchor not in o["indices"] and overlap(*x.T[bad], o["a"], o["b"]):
                a["status"] = "opposing-phrase"
                return
        left = max(
            [0, x.T[left_index - 1][1] if left_index else 0]
            + [x.raw["turns"][str(t)][1] for t in x.turns if t <= left_index]
        )
        right = min(
            [x.D, x.T[r + 1][0] if r + 1 < x.N else x.D]
            + [x.raw["turns"][str(t)][0] for t in x.turns if t > r]
        )
        if left >= right:
            return
        lo, hi = x.T[anchor]
        if not left <= lo < hi <= right:
            return
        candidates = []
        for start, end in x.holes + self.clips[bad]:
            self.steps += 1
            if self.steps >= 4096:
                a["status"] = "cap"
                return
            u0, v0 = (max(start, u, left), min(end, v, right))
            if u0 >= v0:
                continue
            if bad == r and v0 > hi:
                candidates.append((max(u0, hi) - hi, [lo, hi], [max(u0, hi), v0]))
            elif bad == left_index and u0 < lo:
                candidates.append((lo - min(v0, lo), [u0, min(v0, lo)], [lo, hi]))
        if not candidates and x.voice[anchor]:
            for u0, v0 in x.voice[anchor]:
                if not any((start <= u0 < v0 <= end for start, end in self.clips[bad])):
                    continue
                c = (u0 + v0) // 2
                if not (u0 < c < v0 and u < c < v):
                    continue
                ab = ([lo, c], [c, v0]) if bad == r else ([u0, c], [c, hi])
                candidates.append((0, *ab))
        a["candidate_count"] = len(candidates)
        if not candidates:
            return
        for _, newL, newR in sorted(candidates)[:4]:
            valid = True
            for t, proposed in [(left_index, newL), (r, newR)]:
                if not overlap(u, v, *proposed):
                    valid = False
                for o in self.at[t]:
                    self.steps += 1
                    if self.steps >= 4096:
                        a["status"] = "cap"
                        return
                    if (
                        coherent(o)
                        and (o["full"] or o["exact"])
                        and overlap(*x.T[t], o["a"], o["b"])
                        and (not overlap(*proposed, o["a"], o["b"]))
                    ):
                        valid = False
            if not valid:
                continue
            if not newL[1] <= newR[0]:
                continue
            a.update(
                status="aligned",
                indices=[left_index, r],
                before=[x.T[left_index], x.T[r]],
                after=[newL, newR],
                bad=bad,
            )
            self.corrected.update([left_index, r])
            return
        a["status"] = "support-loss"

    def _apply(self, idx):
        x = self.x
        altered = set()
        for entry in self.log[idx:]:
            if entry["op"] not in ("owner", "retime"):
                continue
            a = entry["children"][0]
            p = a["i"]
            status = a["status"]
            if status == "aligned":
                if any(
                    t in x.turns or self.relations.get(t) == "switch" for t in (p - 1, p, p + 1)
                ):
                    a["status"] = "fixed-neighbor"
                    continue
                for t, edge in zip(a["indices"], a["after"], strict=False):
                    if edge == x.T[t]:
                        continue
                    altered.add(t)
                    x.T[t] = edge
                    u, v = edge
                    clips = g.union(
                        (
                            (max(u, left_index), min(v, r))
                            for left_index, r in self.clips[t] + x.holes
                        )
                    )
                    x.voice[t] = clips
                    if not clips:
                        raise AssertionError((t, "retime-no-support"))
                    x.defend.pop(t, None)
                    x.clash.discard(t)
                self.changes.append(a.copy())
            elif status == "switch":
                if any(near in x.turns for near in range(p - 2, p + 3)):
                    continue
                x.turns.add(p)
                x.edges[p] = "turn"
                x.raw["turns"][str(p)] = a["edge"]
                x.term[p] = 0
                x.conflict.pop(p, None)
                self.changes.append(a.copy())
            elif status in ("same", "indirect-only"):
                if status == "same":
                    x.same20.add(p)
                x.suspect.discard(p)
                self.changes.append(a.copy())
        for p in range(1, x.N):
            if p in x.turns or not {x.left[p], x.right[p]} & altered:
                continue
            u = x.T[x.left[p]][1] if x.left[p] is not None else None
            v = x.T[x.right[p]][0] if x.right[p] is not None else None
            z = x.Z[p]
            gap = max(0, v - u) if u is not None and v is not None else 0
            if (u, v) != (z["l"], z["r"]):
                x.term[p] -= round(-0.25 * min(1, z["q"] / 400) * 1000000.0) + round(
                    -0.06 * z["J"] * 1000000.0
                )
                x.Z[p] = dict(z, l=u, r=v, g=gap, q=0, J=0)
                x.hard.discard(p)
            x.conflict.pop(p, None)
            val = x.scores[p]
            mark = val["L"]
            if p not in x.legal or mark is None:
                continue
            if gap >= 350 and mark <= -0.6 and (val["inside"] or x.join.get(p)):
                x.conflict[p] = "joined"
            elif gap < 350 and mark >= 0.6:
                x.conflict[p] = "break"
            elif (
                gap >= 350
                and mark < 0.6
                and any((x.scores.get(t, {}).get("L") or 0) >= 0.6 for t in range(p - 2, p + 3))
            ):
                x.conflict[p] = "shift"
        if altered:
            for i, rows in self.options.items():
                self.options[i] = [
                    row
                    for row in rows
                    if all(
                        c["p"] not in x.turns and (not {x.left[c["p"]], x.right[c["p"]]} & altered)
                        for c in row[-1]
                    )
                ]
        self.changed = bool(self.changes)

    def _accepted(self):
        x = self.x
        result = []
        taken = set()
        for a in sorted(self.bonds, key=lambda m: (m["risk"], m["credit"])):
            i, r = (a["i"], a["j"])
            if any(i < t < r for t in x.turns) or {i, r} & x.same20:
                continue
            if set(a["proof"]) & taken:
                continue
            if any(
                overlap(*z["raw"], *a["raw"]) > 0 and (r <= z["i"] or i >= z["j"]) for z in result
            ):
                continue
            result.append(a)
            taken.update(a["proof"])
        return result

    def advance(self, k, limit, feedback):
        assert k == self.round and len(self.x.ac) == k
        self.round = k + 1
        self.changed = False
        self.changes = []
        x = self.x
        idx = len(self.log)
        self.feedback = set(feedback) if self.enhanced and self.arm != "N" else set()
        active = self.enhanced and k > 0
        if active:
            self._offer()
        self.until(limit, float("inf"))
        if active:
            self._apply(idx)
        ledger = {p: v for p, v in self.ledger().items() if p not in x.turns and p not in x.same20}
        bonds = self._accepted()
        accepted = {(a["i"], a["j"]) for a in bonds}
        self.pairs_changed = accepted != x.pairs20
        x.pairs20 = accepted
        tl, alt = layer(x, ledger, bonds, self.continuations)
        x.ls.append(ledger)
        x.ac.append(dict(timeline=tl, alt=alt))
        self.trace.append(
            dict(
                stage=k + 1,
                used=len(self.log),
                waiting=len(self.pending),
                accepted=[a["credit"] for a in bonds],
                same=sorted(x.same20),
                pairs=sorted(x.pairs20),
                changes=self.changes,
                feedback=sorted(self.feedback),
            )
        )
        return (tl, alt)


def overlapping_origin(o, i, r, u, v):
    return min(o["indices"]) >= i and max(o["indices"]) < r and (overlap(u, v, o["a"], o["b"]) > 0)
