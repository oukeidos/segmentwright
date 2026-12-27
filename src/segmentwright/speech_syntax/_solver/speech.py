import copy
import gzip
import json
import pickle
from collections import defaultdict

from . import alignment
from .graph import code, sha
from .review import Acoustic, layer


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


def stamp(v):
    return sha(code(v))


def store(p, v):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(".tmp-" + p.name)
    b = code(v)
    tmp.write_bytes(gzip.compress(b, compresslevel=1, mtime=0) if p.suffix == ".gz" else b)
    tmp.replace(p)


def save_x(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    data = gzip.compress(pickle.dumps(x, protocol=5), compresslevel=1, mtime=0)
    p.write_bytes(data)
    return sha(data)


def table(x):
    return dict(
        text=sha(x.text.encode()),
        pcm=x.raw["pcm"],
        positions=sorted(x.legal),
        T=x.T,
        voice=x.voice,
        turn=x.raw["turns"],
        same=sorted(x.same20),
        pairs=sorted(x.pairs20),
        split=sorted(x.split21),
        timeline=x.tl,
        ac=x.ac[-1]["alt"]["paths"],
    )


def key(e, x):
    z = x.Z.get(e["i"], {})
    return (
        e["priority"],
        -len(set(e["sources"])),
        -int(bool(z.get("J"))),
        e["a"],
        e["i"],
        e["j"],
        e["id"],
    )


def candidates(o, x):
    groups = defaultdict(list)
    for e in o.events:
        assert 0 <= e["i"] <= e["j"] <= x.N
        if not e["no_text"] and (e["i"] not in x.legal or e["j"] not in x.legal):
            continue
        if e["i"] in x.turns and e["j"] in x.turns:
            continue
        if any(e["i"] < p < e["j"] for p in x.turns):
            continue
        groups[e["id"]].append(e)
    return sorted(
        [min(g, key=lambda a: key(a, x)) for g in groups.values()], key=lambda a: key(a, x)
    )


class Search(Acoustic):
    def until(self, lim, ddl):
        for c in range(len(self.log) + 1, lim + 1):
            if c in self.special:
                if self.todo:
                    e, mode = self.todo.pop(0)
                    rec = self.obs.review(e, mode)
                    assert int(rec["steps"]) <= 4096
                    q = dict(
                        work=self.x.w,
                        round=self.round,
                        credit=c,
                        event=e,
                        id=e["id"],
                        mode=mode,
                        result=rec,
                    )
                    self.reviews.append(q)
                    bill(
                        self,
                        dict(site=e["i"], steps=int(rec["steps"]), id=e["id"], mode=mode),
                        "read22",
                    )
                    continue
            super().until(c, ddl)
            if len(self.log) < c:
                break


def authority(x, reviews):
    by = defaultdict(list)
    record = []
    ghost = []
    intervals = []
    for q in reviews:
        e = q["event"]
        if e["no_text"]:
            ghost.append(dict(id=e["id"], ms=[e["a"], e["b"]], range=None, owner="unknown"))
            continue
        for z in q["result"]["edges"]:
            p = z["p"]
            middle = e["i"] != e["j"]
            if p in x.turns or p not in x.legal:
                continue
            sound = bool(z["voiced"] and z["independent"] and (not z["overlap"]))
            channel = z["m"] == "D" or z["n"] == "D" or z["phrase"] == "D"
            proposed = bool(z["unique"] and sound and z["split"])
            promote = (
                proposed
                and (not z.get("unmapped_middle"))
                and z.get("token")
                and (z["nraw"] not in ("X", "S"))
                and (z["relation"] != "X")
                and (z["m"] == "D")
                and (z["n"] == "D")
                and (z["phrase"] not in ("X", "S"))
                and z["turn"]
            )
            t = dict(
                p=p,
                id=e["id"],
                credit=q["credit"],
                mode=q["mode"],
                range=[e["i"], e["j"]],
                raw=[e["a"], e["b"]],
                bounds=[z["left"], z["right"]],
                voiced=sound,
                unique=bool(z["unique"]),
                channel=channel,
                split=proposed,
                turn=bool(promote),
                relation=z["relation"],
                sources=sorted(set(z["sources"])),
                m=z["m"],
                n=z["n"],
                phrase=z["phrase"],
            )
            record.append(t)
            by[p].append(t)
        if middle:
            intervals.append((e["i"], e["j"], e["id"]))
    admit = set()
    different = set()
    held = set()
    for p, g in by.items():
        left_index, r = x.bounds(p)
        if left_index is None or r is None or (not 0 <= left_index <= r <= x.D):
            continue
        z = max(
            g,
            key=lambda z: (
                z["split"],
                z["turn"],
                z["unique"],
                len(z["sources"]),
                -abs(z["bounds"][0] - left_index) - abs(z["bounds"][1] - r),
                -z["credit"],
            ),
        )
        if not z["split"]:
            continue
        if not x.text[:p].strip() or not x.text[p:].strip():
            continue
        if any(
            k < p
            and x.raw["turns"][str(k)][1] > left_index
            or (k > p and x.raw["turns"][str(k)][0] < r)
            for k in x.turns
        ):
            continue
        admit.add(p)
        if z["turn"] and p not in x.same20 and (not any(u["relation"] in ("S", "X") for u in g)):
            different.add(p)
    accepted = []
    for i, j, tag in sorted(set(intervals)):
        if not {i, j} & admit:
            continue
        for a, b, _ in accepted:
            if i < b and j > a and ((i, j) != (a, b)):
                held.update((a, b, i, j))
        accepted.append((i, j, tag))
    for p, q in zip(sorted(admit), sorted(admit)[1:], strict=False):
        if x.bounds(p)[1] > x.bounds(q)[0] or not x.text[p:q].strip():
            held.update((p, q))
    admit -= held
    different &= admit
    return dict(
        review=record,
        ghost=ghost,
        accepted=sorted(admit),
        turn=sorted(different),
        held=sorted(held),
        owners=[
            dict(
                id=tag,
                range=[i, j],
                left=i in admit or i in x.turns,
                right=j in admit or j in x.turns,
            )
            for i, j, tag in accepted
            if {i, j} & admit
        ],
    )


def project(x, k, ac, decision):
    add = set(decision["accepted"])
    if not add:
        stage(x, k)
        return
    prev = x.ac[k]["alt"]["paths"][0]
    ledger = x.ls[k].copy()
    for p in sorted(add):
        cand = next(t for t in decision["review"] if t["p"] == p and t["split"])
        ledger.setdefault(
            p,
            dict(
                p=p,
                edge=list(x.bounds(p)),
                status="distinct",
                credit=cand["credit"],
                reasons=[cand["id"]],
                sources=[cand["id"]],
                paired=False,
                counter=False,
                cross=[],
            ),
        )
    x.split21 = add
    tl, alt = layer(x, ledger, ac._accepted(), ac.continuations)
    pins = prev[1]
    if not any(pins == t[1] for t in alt["paths"]):
        v = sum((max(0, (-1 if p in pins else 1) * z["margin"]) for p, z in alt["sites"].items()))
        alt["paths"] = sorted(alt["paths"][:3] + [(v, pins)])
    x.ls[k] = ledger
    x.ac[k] = dict(timeline=tl, alt=alt)
    enforce(x, k)
    idx = defaultdict(list)
    for h, (_, ps) in enumerate(alt["paths"]):
        for p in ps:
            idx[p].append(h)
    prev = 0
    last = 0
    spans = []
    for p in sorted(set(idx) | x.turns | {x.N}):
        if p == x.N:
            r = left_index = x.D
            kind = "end"
            ids = []
        elif p in x.turns:
            left_index, r = x.raw["turns"][str(p)]
            kind = "turn"
            ids = ["confirmed"]
        else:
            left_index, r = x.bounds(p)
            top = min((x.raw["turns"][str(t)][0] for t in x.turns if t > p), default=x.D)
            left_index = max(last, min(top, left_index))
            r = max(left_index, min(top, r))
            kind = "review" if p in add | x.suspect or len(idx[p]) < len(alt["paths"]) else "pause"
            ids = alt["sites"].get(p, {}).get("proof", [])
        assert last <= left_index <= r <= x.D, (x.w, last, left_index, r)
        spans.append(
            dict(
                start=prev,
                end=p,
                text=x.text[prev:p],
                edge_ms=[left_index, r],
                right=dict(at=p, kind=kind, evidence=ids, options=idx.get(p, [])),
                relation="switch" if kind == "turn" else "undetermined",
            )
        )
        last = r
        prev = p
    tl["spans"] = spans
    stage(x, k)


def stage(x, k):
    rec = x.ac[k]
    x.tl = rec["timeline"]
    x.alternatives = rec["alt"]
    return x.ls[k]


def enforce(x, k):
    if not x.split21:
        return
    alt = x.ac[k]["alt"]
    alt["paths"] = [(loss, tuple(sorted(set(pins) | x.split21))) for loss, pins in alt["paths"]]
    tl = x.ac[k]["timeline"]
    spans = tl["spans"]
    for p in sorted(x.split21):
        t = next((i for i, a in enumerate(spans) if a["end"] >= p))
        cur = spans[t]
        right = dict(
            at=p,
            kind="review",
            evidence=["relation-pending"],
            options=list(range(len(alt["paths"]))),
        )
        if cur["end"] == p:
            cur.update(right=right, relation="undetermined")
            continue
        i = cur["start"]
        assert i < p
        lo = spans[t - 1]["edge_ms"][1] if t else 0
        hi = cur["edge_ms"][0]
        a, b = x.bounds(p)
        a = max(lo, min(hi, a))
        b = max(a, min(hi, b))
        spans.insert(
            t,
            dict(
                start=i,
                end=p,
                text=x.text[i:p],
                edge_ms=[a, b],
                relation="undetermined",
                right=right,
            ),
        )
        cur.update(start=p, text=x.text[p : cur["end"]])


def bill(a, t, op):
    pos = len(a.log) + 1
    p = t["site"]
    a.depth[pos] = 1
    assert 0 <= t["steps"] <= 4096
    a.log.append(
        dict(
            credit=pos,
            site=p,
            op=op,
            parent=0,
            depth=1,
            steps=t["steps"],
            children=[],
            record=t,
            reserved=pos % 4 == 0,
        )
    )


def run(x, observer, moved, diag, folder):
    """Accumulate three acoustic decisions and persist only the final state."""
    n = (x.D + 29999) // 30000
    initial = set(x.turns)
    corrections = list(alignment.recovery(x, observer))
    ac = Search(x, "A")
    ac.reviews = []
    ac.obs = observer
    fixed = candidates(observer, x)
    # Defer events touching a relocated turn until the independent ones are checked.
    fixed.sort(key=lambda e: e["i"] in moved or e["j"] in moved)
    for k, limit in enumerate((n * 2, n * 4, n * 8)):
        used = {r["id"] for r in ac.reviews}
        ac.todo = [(e, 320) for e in fixed if e["id"] not in used]
        ac.special = set(range((0, n * 2, n * 4)[k] + 2, limit + 1, 4))
        ac.advance(k, limit, set())
        assert len(ac.log) <= limit
    decision = authority(x, ac.reviews)
    result = copy.deepcopy(x)
    project(result, 2, ac, decision)
    alignment.revise(result, 2, observer, corrections, diag)
    assert initial <= result.turns and result.turns.isdisjoint(result.split21)
    snapshot = save_x(folder / "snapshot.bin.gz", result)
    store(folder / "meta.json.gz", dict(table=table(result), snapshot=snapshot, changes=diag))
