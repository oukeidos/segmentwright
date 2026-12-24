from collections import defaultdict
from itertools import combinations, pairwise
from unicodedata import normalize

from .unicode import G, View, identity, units

MATCH_MS = 480
FLANK_MS = 320
LONG_QUIET_MS = 1000


def known(value):
    return value is not None and value != ""


def ordinal(row):
    for name in ("idx", "ordinal", "index"):
        if row.get(name) is not None:
            return int(row[name])
    return int(str(row["id"]).rsplit(".", 1)[-1])


def voiced(x, r):
    if r.get("ambiguous") or not r["indices"]:
        return set()
    hits = {i for i in r["indices"] if any((a < r["b"] and r["a"] < b for a, b in x.voice[i]))}
    if not hits:
        return set()
    raw = r["text"]
    if r.get("exact"):
        a, b = (min(r["indices"]), max(r["indices"]) + 1)
        key = identity(raw)
        return hits if key and key == identity(x.text[a:b]) else set()
    ix = [
        (a, b) for a, b in units(raw) for c in normalize("NFKC", raw[a:b]).casefold() if c.isalnum()
    ]
    if len(ix) != len(r.get("norm", "")):
        return set()
    literal = set()
    for j, i in r.get("matches", ()):
        if not 0 <= j < len(ix) or i not in hits:
            continue
        a, b = ix[j]
        key = identity(raw[a:b])
        cluster = G.match(x.text, i)
        if key and cluster and (key == identity(cluster.group())):
            literal.add(i)
    return literal


def anchors(x, r):
    return bool(voiced(x, r))


def supported(x, p):
    return x.Z[p]["q"] > 0 or (x.scores[p].get("L") or 0) > 0


def simultaneous(a, b):
    return a["a"] < b["b"] and b["a"] < a["b"]


class Evidence:
    def __init__(self, x):
        self.x = x
        self.view = view = View(x.text, x.legal)
        self.sites = set(view.slots.values())
        self.fixed = x.turns | x.split21
        self.blocked = self.fixed | x.same20
        self.locked = {view.at(p) for p in self.blocked} | self.blocked
        self.rows = [o for o in x.obs.values() if o["src"] == "moss"]
        self.windows = defaultdict(dict)
        self.linked = {view.at(p) for p in x.join if "moss" in x.join[p]}
        self.placed = set()
        self.positions = {}
        for r in self.rows:
            if r.get("window") is not None:
                w = self.windows[r["window"]]
                try:
                    index = ordinal(r)
                except (ValueError, TypeError):
                    pass
                else:
                    w[index] = r if index not in w else None
            ids = {view.pos(i) for i in r["indices"]} - {None}
            self.positions[r["id"]] = ids
            self.placed.update(ids)
            if not r.get("ambiguous"):
                for i in ids:
                    if i + 1 in ids and i + 1 in view.slots:
                        self.linked.add(view.slots[i + 1])

    def pairs(self):
        for rows in self.windows.values():
            for i, left_index in sorted(rows.items()):
                if left_index and rows.get(i + 1):
                    yield (left_index, rows[i + 1], rows.get(i - 1), rows.get(i + 2))

    def edge(self, r, side):
        ids = self.positions[r["id"]]
        if not ids or not r.get(side) or r.get("ambiguous"):
            return None
        first = side == "left"
        i = min(ids) if first else max(ids)
        d = 1 if first else -1
        j = i
        while j + d in ids:
            j += d
        view = self.view
        key = identity(self.x.text[view.starts[min(i, j)] : view.ends[max(i, j)]])
        raw = identity(r["text"])
        if not key or not (raw.startswith(key) if first else raw.endswith(key)):
            return None
        return view.slots.get(i if first else i + 1)

    def open(self, p):
        if p not in self.sites or p in self.locked or p in self.linked:
            return False
        x = self.x
        if x.scores.get(p, {}).get("inside", True):
            return False
        u, v = x.bounds(p)
        if u is None or v is None or u > v:
            return False
        return not any(
            q < p and x.bounds(q)[1] > u or (q > p and x.bounds(q)[0] < v) for q in self.fixed
        )

    def near(self, p, a, b):
        u, v = self.x.bounds(p)
        return None not in (u, v) and max(abs(a - u), abs(b - v)) < MATCH_MS

    def locate(self, left_index, r, note):
        if not anchors(self.x, left_index) or not anchors(self.x, r):
            return "no-anchors"
        left, right = (self.positions[left_index["id"]], self.positions[r["id"]])
        if not left or not right:
            return "no-anchors"
        i, j = (max(left) + 1, min(right))
        a, b = (left_index["b"], r["a"])
        lo, hi = (self.view.ends[i - 1], self.view.starts[j])
        note.update(ms=[a, b], between=[lo, hi])
        if a > b or i > j:
            return "overlap"
        if any(lo <= p <= hi for p in self.blocked):
            return "protected"
        options = []
        for slot in range(i, j + 1):
            p = self.view.slots.get(slot)
            if self.open(p) and self.near(p, a, b):
                options.append((p, self.x.Z[p]["q"]))
        note["options"] = options
        if not options:
            return "timing-or-word"
        eligible = [p for p, q in options if q > 0] or [p for p, _ in options]
        if len(eligible) != 1:
            return "tied"
        (p,) = eligible
        note.update(p=p, edge=self.x.bounds(p))
        return "different" if left_index["speaker"] != r["speaker"] else "same"

    def triad(self, left_index, r, h, t):
        if left_index["b"] > r["a"] or left_index["speaker"] == r["speaker"]:
            return
        a, b = (left_index["b"], r["a"])
        if any(self.near(q, a, b) for q in self.fixed):
            return
        left, right = (self.positions[left_index["id"]], self.positions[r["id"]])
        if left and right and (max(left) >= min(right)):
            return
        pos = {
            self.edge(o, side)
            for o, side in [(left_index, "right"), (r, "left")]
            if anchors(self.x, o)
        }
        options = [p for p in pos if self.open(p) and self.near(p, a, b) and supported(self.x, p)]
        if len(options) != 1:
            return
        (p,) = options
        before = max((q for q in self.fixed if q < p), default=None)
        after = min((q for q in self.fixed if q > p), default=None)
        if (
            h
            and before is not None
            and (h.get("speaker") == r["speaker"])
            and (h["b"] <= left_index["a"])
            and self.near(before, h["b"], left_index["a"])
        ):
            return p
        if (
            t
            and after is not None
            and (t.get("speaker") == left_index["speaker"])
            and (r["b"] <= t["a"])
            and self.near(after, r["b"], t["a"])
        ):
            return p

    def unassigned(self, p, side):
        x, view = (self.x, self.view)
        forward = side == "right"
        left_index, r = x.bounds(p)
        lo, hi = (r, r + FLANK_MS) if forward else (left_index - FLANK_MS, left_index)
        cursor = view.pos(view.after(p) if forward else view.before(p))
        active = []
        while cursor is not None and 0 <= cursor < len(view.steps):
            edge = view.slots.get(cursor if forward else cursor + 1)
            if edge is not None and edge != p:
                if edge in self.fixed or x.Z[edge]["q"] > 0:
                    break
            if cursor in self.placed:
                return False
            i, j = view.steps[cursor]
            active.extend(
                (
                    (max(lo, a), min(hi, b))
                    for spans in x.voice[i:j]
                    for a, b in spans
                    if a < hi and lo < b
                )
            )
            cursor += 1 if forward else -1
        else:
            return False
        return bool(active) and (
            not any((o["a"] < b and a < o["b"] for a, b in active for o in self.rows))
        )

    def margins(self):
        g = defaultdict(list)
        x = self.x
        for r in self.rows:
            if r.get("window") is None or not anchors(x, r):
                continue
            for side in ("left", "right"):
                p = self.edge(r, side)
                if not self.open(p) or x.Z[p]["q"] <= 0 or (x.scores[p].get("L") or 0) <= 0:
                    continue
                a, b = x.bounds(p)
                if a >= b or abs(r["a"] - b if side == "left" else r["b"] - a) >= MATCH_MS:
                    continue
                g[p, side].append(r)
        for (p, side), group in sorted(g.items()):
            common = {
                v["id"]
                for a, b in combinations(group, 2)
                if a["window"] != b["window"] and simultaneous(a, b) and voiced(x, a) & voiced(x, b)
                for v in (a, b)
            }
            if common and self.unassigned(p, side):
                yield dict(p=p, side=side, uid=sorted(common), kind="unassigned")


def locate(x, left_index, r, note):
    return Evidence(x).locate(left_index, r, note)


def decide(x):
    obs = Evidence(x)
    pairs, accepted, denied = ([], set(), set())
    for left_index, r, _, _ in obs.pairs():
        note = dict(pair=[left_index["id"], r["id"]])
        pairs.append(note)
        if not known(left_index.get("speaker")) or not known(r.get("speaker")):
            note["status"] = "unknown"
            continue
        note["change"] = left_index["speaker"] != r["speaker"]
        status = note["status"] = obs.locate(left_index, r, note)
        if status in ("same", "different"):
            (denied if status == "same" else accepted).add(note["p"])
    for a, b in pairwise(sorted(accepted)):
        if x.bounds(a)[1] > x.bounds(b)[0]:
            denied.update((a, b))
    unsupported = {p for p in accepted - denied if not supported(x, p)}
    return (
        accepted - denied - unsupported,
        dict(
            unsupported=sorted(unsupported),
            windows=len(obs.windows),
            segments=len(obs.rows),
            pairs=pairs,
            conflict=sorted(accepted & denied),
        ),
    )


def moves32(x, log):
    obs = Evidence(x)
    view = obs.view
    clean = [
        o
        for o in obs.rows
        if o.get("window") is not None and obs.positions[o["id"]] and (not o.get("ambiguous"))
    ]
    for p in sorted(obs.sites - obs.locked):
        if x.Z[p]["q"] < LONG_QUIET_MS or not x.scores[p]["inside"]:
            continue
        a, b = x.bounds(p)
        if None in (a, b) or b - a < LONG_QUIET_MS:
            continue
        item = dict(kind="gap", p=p, status="no-paired-phrases")
        log.append(item)
        prev, start = (view.pos(view.before(p)), view.pos(view.after(p)))
        across = [o for o in clean if {prev, start} <= obs.positions[o["id"]]]
        if not across or any(o["b"] >= b or o["a"] >= a for o in across):
            continue
        ends = defaultdict(list)
        for o in across:
            q = obs.edge(o, "right")
            if q is None or o["b"] <= a:
                continue
            end = view.pos(view.before(q))
            if all(j in obs.positions[o["id"]] for j in range(prev, end + 1)):
                ends[q].append(o)
        if not ends:
            continue
        q = max(ends)
        if (
            not obs.open(q)
            or (x.scores[q].get("L") or 0) <= 0
            or any(p <= k <= q for k in obs.locked if k is not None)
        ):
            continue
        if any(o["a"] >= b and any(p <= i < q for i in o["indices"]) for o in clean):
            continue
        stop = max(o["b"] for o in ends[q])
        right = view.after(q)
        if right is None or x.T[right][0] != x.T[q][0]:
            continue
        tail = [
            o for o in clean if obs.edge(o, "left") == q and stop < o["a"] <= x.T[right][0] < o["b"]
        ]
        if (
            len({o["window"] for o in tail}) < 2
            or len({o["window"] for group in ends.values() for o in group}) < 2
        ):
            continue
        if max(o["a"] for o in tail) >= min(o["b"] for o in tail):
            continue
        chunks = []
        last, ms = (p, a)
        for h, group in sorted(ends.items()):
            finish = max(o["b"] for o in group)
            if ms >= finish or last >= h:
                break
            chunks.append([last, h, ms, finish])
            last, ms = (h, finish)
        if last != q:
            continue
        item["status"] = "matched"
        yield dict(
            p=p,
            q=q,
            basis="matched",
            chunks=chunks,
            original=[a, b],
            starts=[o["a"] for o in tail],
            support=sorted({o["id"] for group in [*ends.values(), tail] for o in group}),
        )


def local(x, splits, moves):
    denied, rejected = (set(), set())
    for p, q in pairwise(sorted(splits)):
        if x.bounds(p)[1] > x.bounds(q)[0]:
            denied.update((p, q))
    for i, event in enumerate(moves):
        p, q = (event["p"], event["q"])
        a, b = event["original"]
        for t in splits:
            u, v = x.bounds(t)
            if p <= t <= q or (t < p and v > a) or (t > q and u < b):
                denied.add(t)
                rejected.add(i)
        for j, other in enumerate(moves[:i]):
            left_index, r = (other["p"], other["q"])
            u, v = other["original"]
            if (
                max(p, left_index) <= min(q, r)
                or max(a, u) < min(b, v)
                or set(event["support"]) & set(other["support"])
            ):
                rejected.update((i, j))
    return (sorted(splits - denied), [m for i, m in enumerate(moves) if i not in rejected])


def install():
    from . import dialogue as dialogue31
    from . import snapshots as pipeline32

    dialogue31.anchors, dialogue31.locate, dialogue31.decide = (anchors, locate, decide)
    pipeline32.decide = decide
