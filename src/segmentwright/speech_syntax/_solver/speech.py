import copy
import gzip
import json
import pickle
import resource
import time
from collections import defaultdict

from . import acoustic_source as boot21
from . import search as s
from .graph import code, sha
from .profile import D as D22
from .rebuild import bill, enforce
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


def canonical(q):
    return {k: v for k, v in q.items() if k != "elapsed_us"}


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


def choose_mode(q):
    es = q["result"]["edges"]
    if any(z.get("overlap") or z["relation"] == "X" for z in es):
        return "voice"
    if q["event"]["kind"] == "middle" and any(not z["unique"] for z in es):
        return 160
    return 640 if any(z["m"] == "?" or z["n"] == "?" for z in es) else "corrected"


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


def queue(fixed, history, adaptive):
    used = {(a["id"], a["mode"]) for a in history}
    pending = [(e, 320) for e in fixed if (e["id"], 320) not in used]
    if not adaptive or not history:
        return pending
    again = []
    for q in history:
        e = q["event"]
        es = q["result"]["edges"]
        if not es or all(z["turn"] for z in es):
            continue
        if (
            any(z["split"] for z in es)
            and len(es) == 1
            and (not any(z["relation"] == "X" for z in es))
        ):
            continue
        m = choose_mode(q)
        if (e["id"], m) in used:
            continue
        if not any(
            z["m"] in ("D", "X") or z["n"] == "D" or z["phrase"] in ("D", "X") or z["independent"]
            for z in es
        ):
            continue
        again.append((e, m))
        used.add((e["id"], m))
    return sorted(again + pending, key=lambda t: (t[0]["priority"], int(t[1] == 320)))


class Search(Acoustic):
    def until(self, lim, ddl):
        for c in range(len(self.log) + 1, lim + 1):
            if c in self.special:
                if self.skip:
                    bill(self, dict(site=0, steps=0, round=self.round), "opportunity")
                    continue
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


def authority(x, reviews, answers):
    by = defaultdict(list)
    record = []
    ghost = []
    intervals = []
    for q in reviews:
        e = q["event"]
        a = answers.get(q["credit"], {})
        if e["no_text"]:
            ghost.append(dict(id=e["id"], ms=[e["a"], e["b"]], range=None, owner="unknown"))
            continue
        for z in q["result"]["edges"]:
            p = z["p"]
            middle = e["i"] != e["j"]
            if p in x.turns or p not in x.legal:
                continue
            if a:
                assert a["id"] == e["id"] and int(a["i"]) == e["i"] and (int(a["j"]) == e["j"])
            extra = bool(
                a.get("middle") and (a.get("left") if p == e["i"] else a.get("right"))
                if middle
                else a.get("left") and a.get("right")
            )
            against = bool(a.get("across")) and (not extra)
            unique = bool(z["unique"] or extra)
            sound = bool(z["voiced"] and z["independent"] and (not z["overlap"]))
            channel = z["m"] == "D" or z["n"] == "D" or z["phrase"] == "D"
            proposed = unique and sound and (not against) and (z["split"] or (extra and channel))
            promote = (
                proposed
                and (not z.get("unmapped_middle"))
                and z.get("token")
                and (z["nraw"] not in ("X", "S"))
                and (z["relation"] != "X")
                and (z["m"] == "D")
                and (z["n"] == "D")
                and (z["phrase"] not in ("X", "S"))
                and (z["turn"] or extra)
            )
            t = dict(
                p=p,
                id=e["id"],
                credit=q["credit"],
                mode=q["mode"],
                range=[e["i"], e["j"]],
                raw=[e["a"], e["b"]],
                bounds=[z["left"], z["right"]],
                extra=extra,
                against=against,
                voiced=sound,
                unique=unique,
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
                z["extra"],
                z["turn"],
                z["unique"],
                len(z["sources"]),
                -abs(z["bounds"][0] - left_index) - abs(z["bounds"][1] - r),
                -z["credit"],
            ),
        )
        if not z["split"] or any(u["against"] for u in g):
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


def project(x, k, ac, decision, arm):
    add = set(decision["accepted"])
    turn = set(decision["turn"]) if arm in ("04", "05", "06", "mute", "cap05") else set()
    split = add - turn if arm != "02" else set()
    if not add:
        s.stage(x, k)
        return
    prev = x.ac[k]["alt"]["paths"][0]
    ledger = x.ls[k].copy()
    for p in sorted(turn):
        x.turns.add(p)
        x.edges[p] = "turn"
        x.raw["turns"][str(p)] = list(x.bounds(p))
        x.term[p] = 0
        x.conflict.pop(p, None)
        x.same20.discard(p)
        ledger.pop(p, None)
    for p in sorted(add - turn):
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
    x.split21 = split
    tl, alt = layer(x, ledger, ac._accepted(), ac.continuations)
    pins = tuple(p for p in prev[1] if p not in turn)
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
    s.stage(x, k)


def run(w, arm, root=D22, limits=None, observer=None, answers=None, mask=None):
    start = time.perf_counter()
    cpu = time.process_time()
    x = boot21.make_source(w)
    n = (x.D + 29999) // 30000
    initial = set(x.turns)
    indexed = arm not in ("01", "slots")
    t0 = time.perf_counter()
    if indexed and observer is None:
        from . import alignment_index as obs22

        observer = obs22.build(x)
    ti = time.perf_counter() - t0
    ac = Search(x, "A")
    ac.reviews = []
    ac.skip = arm == "slots"
    ac.obs = observer
    fixed = candidates(observer, x) if indexed else []
    stages = []
    spent = []
    for k, lim in enumerate(limits or [n * 2, n * 4, n * 8]):
        ac.todo = queue(fixed, ac.reviews, arm in ("05", "06", "mute", "cap05"))
        ac.special = (
            set(range([0, n * 2, n * 4][k] + 2, lim + 1, 4))
            if arm not in ("01", "index")
            else set()
        )
        if ac.skip:
            ac.special = set(mask[k])
        ac.advance(k, lim, set())
        paid = [z["credit"] for z in ac.log if z["op"] == "read22" and z["credit"] > len(spent)]
        spent = list(ac.log)
        live = {c: a for c, a in (answers or {}).items() if a["round"] <= k + 1}
        for a in list(live.values()):
            for revised in a.get("supersedes", []):
                live[revised["credit"]] = revised
        decision = authority(x, ac.reviews, live)
        y = copy.deepcopy(x)
        project(y, k, ac, decision, arm)
        assert initial <= y.turns and y.turns.isdisjoint(y.split21)
        h = table(y)
        suffix = root / "sound" / arm / w
        filehash = save_x(suffix / f"{k + 1}.bin.gz", y)
        owner = dict(
            work=w,
            round=k + 1,
            arm=arm,
            decision=decision,
            table=h,
            spent=len(ac.log),
            clock_changed=ac.changed,
            paid=paid,
            request_hash=stamp([canonical(t) for t in ac.log]),
            owner=stamp([h, decision]),
            snapshot=filehash,
        )
        store(suffix / f"{k + 1}.json.gz", owner)
        stages.append({t: v for t, v in owner.items() if t not in ("table", "decision")})
        assert len(ac.log) <= lim
    meta = dict(
        work=w,
        arm=arm,
        chars=x.N,
        legal=len(x.legal),
        ms=x.D,
        initial=len(initial),
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        index=ti,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        stages=stages,
        events=len(fixed),
    )
    store(
        suffix / "log.json.gz",
        dict(
            meta=meta,
            logs=[canonical(z) for z in ac.log],
            queries=ac.reviews,
            answers=answers or {},
        ),
    )
    return meta
