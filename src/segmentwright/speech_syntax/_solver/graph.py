"""Speech observations, legal positions, and the bounded exploration queue."""

import gzip
import hashlib
import json
import resource
import time
import unicodedata
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import regex

clock = time.perf_counter


def code(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


def write(p, x):
    b = code(x)
    p.write_bytes(gzip.compress(b, compresslevel=2, mtime=0) if p.suffix == ".gz" else b)


def union(parts):
    out = []
    for a, b in sorted(parts):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


class Request(NamedTuple):
    site: int
    op: str
    risk: int
    value: int
    novel: bool
    parent: int = 0
    alt: bool = False
    skip: int = 0


class Queue:
    def __init__(self, mode):
        self.mode = mode
        self.live = {}
        self.used = set()
        self.log = []
        self.visits = Counter()
        self.order = {}
        self.depth = {}

    def add(self, q):
        if q.value and q not in self.used and (self.mode != "batch" or not q.parent):
            self.live.setdefault(q, len(self.log))

    def valid(self, q):
        return True

    def next(self):
        active = [q for q in self.live if self.valid(q)]
        if not active:
            return
        if self.mode == "fixed":
            return min(
                active,
                key=lambda q: (
                    self.visits[q.site],
                    self.order.setdefault(q.site, (-q.risk * q.value, q.site)),
                    self.live[q],
                    q.parent,
                    q.op,
                ),
            )
        if self.mode == "batch":
            return min(active, key=lambda q: (q.risk != 3, -q.risk * q.value, q.site, q.op, q.skip))
        if self.mode == "multi" and len(self.log) % 4 == 3:
            choices = (
                [q for q in active if q.novel and (not q.parent)],
                [q for q in active if q.alt],
            )
            a = len(self.log) // 4 % 2
            active = choices[a] or choices[1 - a] or active
        return min(
            active,
            key=lambda q: (
                q.risk != 3,
                -q.risk * q.value,
                self.visits[q.site],
                self.live[q],
                q.site,
                q.op,
                q.parent,
            ),
        )

    def until(self, limit, deadline):
        while len(self.log) < limit and clock() < deadline:
            q = self.next()
            if not q:
                break
            del self.live[q]
            self.used.add(q)
            self.visits[q.site] += 1
            self.depth[len(self.log) + 1] = 1 + self.depth.get(q.parent, 0)
            entry = {
                "credit": len(self.log) + 1,
                **q._asdict(),
                "depth": self.depth[len(self.log) + 1],
            }
            entry.update(
                estimate=1,
                priority=q.risk * q.value,
                remaining=len(self.live),
                reserved=self.mode == "multi" and len(self.log) % 4 == 3,
            )
            begin = clock()
            self.log.append(entry)
            self.expand(q, entry)
            entry["elapsed_us"] = round(1000000.0 * (clock() - begin))
            assert entry["steps"] <= 4096 and len(entry["children"]) <= 4
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 2048 * 1024:
                raise MemoryError()


def lexical(ch):
    return unicodedata.category(ch)[0] in "LNS"


class Source:
    def __init__(self, w):
        d = tr = self.raw = read(Path("source") / (w + ".json.gz"))
        self.w = w
        self.text = t = d["text"]
        self.N = n = len(t)
        self.D = d["D"]
        self.turns = {int(i) for i in d["turns"]}
        self.edges = dict.fromkeys(self.turns, "turn")
        self.T = d["times"]
        self.Z = {int(i): z for i, z in d["Z"].items()}
        assert len(self.T) == n
        self.legal = {m.end() for m in regex.finditer("\\X", t) if m.end() < n}
        self.legal = {
            i
            for i in self.legal
            if not (
                unicodedata.category(t[i]) in ("Pe", "Po", "Pf")
                or unicodedata.category(t[i - 1]) in ("Ps", "Pi")
                or (t[i - 1 : i + 1].isascii() and t[i - 1 : i + 1].isalnum())
            )
        }
        self.left = {}
        self.right = {}
        prev = None
        for i, ch in enumerate(t):
            self.left[i] = prev
            if lexical(ch):
                prev = i
        prev = None
        for i in reversed(range(n)):
            if lexical(t[i]):
                prev = i
            self.right[i] = prev
        self.voice = [[] for _ in t]
        self.flank = defaultdict(list)
        self.join = defaultdict(set)
        self.holes = tr["holes"]
        self.head = {}
        self.tail = {}
        self.mapped = defaultdict(set)
        for seg in d["support"]:
            for i in range(seg["start"], seg["end"]):
                a, b = self.T[i]
                self.voice[i] = union(((max(a, s), min(b, e)) for s, e in seg["support"]))
        for inds, arr in tr["fixed_support"]:
            if not inds or not arr:
                continue
            left_index, r = (min(inds), max(inds))
            starts = [a for a, b, parts, key in arr]
            ends = [b for a, b, parts, key in arr]
            self.head[left_index] = (min(starts) - 240, max(starts) + 180)
            self.tail[r] = (min(ends) - 150, max(ends) + 420)
            for i in inds:
                a, b = self.T[i]
                self.voice[i] = union(
                    self.voice[i]
                    + [(max(a, s), min(b, e)) for _, _, parts, _ in arr for s, e in parts]
                )
        obs = tr["observations"]
        self.obs = {o["id"]: o for o in obs}
        moss = defaultdict(list)
        for o in obs:
            if not o["indices"] or o["ambiguous"]:
                continue
            ids = sorted(set(o["indices"]))
            for a, b in pairwise(ids):
                if b == a + 1:
                    self.join[b].add(o["src"])
            if o["src"] == "moss":
                moss[o["window"]].append(o)
            if o["left"]:
                self.mapped[ids[0]].add((o["src"], "L"))
            if o["right"]:
                self.mapped[ids[-1] + 1].add((o["src"], "R"))
        for group in moss.values():
            for a, b in pairwise(sorted(group, key=lambda o: o["a"])):
                i = max(a["indices"]) + 1
                j = min(b["indices"])
                if (
                    i > j
                    or j - i > 4
                    or (not (a["right"] and b["left"]))
                    or (a["b"] - b["a"] > 300)
                ):
                    continue
                for p in range(i, j + 1):
                    if p not in self.legal:
                        continue
                    self.flank[p].append(
                        (a["id"], b["id"], a["speaker"] != b["speaker"], a["b"], b["a"], i == j)
                    )
        self.events = tr["events"]
        self.middle = tr["middle"]
        self.absent = sum(not o["indices"] for o in obs)
        self.stats = {
            "chars": n,
            "legal": len(self.legal),
            "obs": len(obs),
            "unaligned": self.absent,
            "holes": len(self.holes),
            "events": len(self.events),
            "middle": len(self.middle),
            "turns": len(self.turns),
            "speech_ms": self.D,
        }

    def cut(self, p):
        s = self.scores.get(p, {})
        if not s.get("available") and (not s.get("inside")):
            return 0
        if p not in self.legal:
            return 3
        inside = s.get("inside", 0)
        return (
            3
            if inside and self.join.get(p)
            else 2
            if inside or (len(self.join.get(p, ())) >= 2 and s.get("available") and (s["L"] < 0.04))
            else 1
            if s.get("available") and s["L"] < 0.1
            else 0
        )

    def bounds(self, p):
        z = self.Z[p]
        return (z["l"] or self.T[p - 1][1], z["r"] or self.T[p][0])


class Speech(Queue):
    def __init__(self, x, mode):
        super().__init__(mode)
        self.x = x
        self.pool = defaultdict(list)
        self.options = defaultdict(list)
        self.chosen = {}
        self.ev = defaultdict(list)
        self.pairs = defaultdict(list)
        for e in x.events:
            for a in e["alternatives"]:
                self.ev[a["i"]].append((e, a))
            if e.get("selected") and e["selected"].get("kind") == "turn":
                continue
            for p in set(e["both"] + e["pool"] + e["local"]):
                if p in x.legal and (e["M"] or e["silent"] >= 450):
                    self.pool[p].append(e["id"])
        for m in x.middle:
            i, j = (m["i"], m["j"])
            if (m["separate"] or m["paired"]) and i in x.legal and (j in x.legal):
                self.pairs[i].append(m)
                self.pairs[j].append(m)
        for p in sorted(x.legal - x.turns):
            z = x.Z[p]
            fl = x.flank.get(p, [])
            if not (
                fl or self.pool.get(p) or self.pairs.get(p) or (z["q"] >= 450) or (z["g"] >= 600)
            ):
                continue
            r = (
                3
                if any(a[2] for a in fl) or any((e["M"] and p in e["both"] for e, a in self.ev[p]))
                else 2
                if fl or self.pairs.get(p) or z["q"] >= 450
                else 1
            )
            self.add(Request(p, "map", r, 2 if r >= 2 else 1, not self.ev[p]))
            if self.pairs.get(p):
                self.add(Request(p, "pair", r, 2, not self.ev[p]))

    def validate(self, p, refine=False):
        x = self.x
        z = x.Z[p]
        fl = x.flank.get(p, [])
        ev = self.ev[p]
        a, b = x.bounds(p)
        cross = x.join.get(p, set())
        direct = [
            f for f in fl if f[2] and f[-1] and (abs(a - f[3]) < 480) and (abs(b - f[4]) < 480)
        ]
        contrary = any(not f[2] for f in fl) or any((e["contrary"] for e, _ in ev))
        conf = [
            e["id"]
            for e, o in ev
            if e["M"]
            and e["D"]
            and o["reliable"]
            and (p in e["both"])
            and (not e["over"])
            and (not o["foreign"])
        ]
        reasons = [*conf, *[i for f in fl for i in f[:2]]]
        if refine:
            lk, rk = (x.left[p], x.right[p])
            co = x.mapped.get(p, set())
            tight = ("cohere", "L") in co and ("cohere", "R") in co
            if lk is not None and rk is not None and (lk in x.tail) and (rk in x.head):
                a, b = (x.tail[lk][1] - 420, x.head[rk][0] + 240)
        else:
            tight = False
        known = (
            x.left[p] is not None
            and x.right[p] is not None
            and x.voice[x.left[p]]
            and x.voice[x.right[p]]
        )
        protect = "moss" in cross or bool(cross and (not direct) and (max(z["g"], z["q"]) < 300))
        gap = min(b - a, max(z["q"], z["g"]))
        result = "pending"
        if not known:
            result = "no-voice"
        elif protect:
            result = "continuous"
        elif (
            direct
            and conf
            and (not contrary)
            and (not cross)
            and (not any(abs(p - v) <= 2 for v in x.turns))
            and (tight or len(direct) > 1)
        ):
            result = "distinct"
        elif (
            fl
            and (not contrary)
            and (direct or (gap >= 180 and (tight or conf)))
            or gap >= 600
            or (tight and gap >= 300)
        ):
            result = "distinct"
        return dict(
            p=p,
            edge=[a, b],
            status=result,
            reasons=sorted(set(reasons)),
            counter=bool(contrary),
            cross=sorted(cross),
            sources=self.pool.get(p, []),
            paired=tight,
            quality=(
                3 if result == "switch" else 2 if result == "distinct" else 0,
                int(bool(direct)),
                int(tight),
                gap,
            ),
        )

    def valid(self, q):
        return not (q.parent and self.mode == "lead" and (self.chosen.get(q.site) != q.parent))

    def expand(self, q, log):
        x = self.x
        p = q.site
        idx = len(self.log)
        choices = []
        steps = 0
        if q.op == "pair":
            for m in self.pairs[p]:
                i, j = (m["i"], m["j"])
                steps += 1
                if i >= j or steps > 100:
                    break
                if m["raw"][1] <= m["raw"][0]:
                    continue
                choices.append((i, j))
        elif q.op == "refine":
            choices = [
                tuple(logical["p"] for logical in self.log[q.parent - 1]["children"][q.skip])
            ]
        else:
            choices = [(p,)]
            a, b = x.bounds(p)
            for o, t in [(x.obs[i], k) for f in x.flank.get(p, []) for k, i in enumerate(f[:2])]:
                for pl in o["placements"]:
                    if pl["indices"]:
                        choices.append((min(pl["indices"]) if t else max(pl["indices"]) + 1,))
            choices.extend(
                (i,)
                for i in sorted(
                    range(max(1, p - 2), min(x.N, p + 3)),
                    key=lambda i: abs(x.bounds(i)[0] - a) + abs(x.bounds(i)[1] - b),
                )
                if self.pool.get(i) or x.flank.get(i)
            )
        kids = []
        for ps in dict.fromkeys(choices):
            if len(kids) == 4:
                break
            if not all(i in x.legal and i not in x.turns for i in ps):
                continue
            child = [self.validate(i, q.op == "refine") for i in ps]
            steps += len(child)
            kids.append(child)
        log.update(children=kids, steps=steps)
        ranked = sorted(
            range(len(kids)),
            key=lambda j: (min(c["quality"] for c in kids[j]), -abs(kids[j][0]["p"] - p)),
            reverse=True,
        )
        for k, j in enumerate(ranked):
            ch = kids[j]
            score = min(c["quality"] for c in ch)
            if score[0] > 0:
                self.options[p].append((score, idx, j, ch))
            if (
                q.op != "refine"
                and (not (self.mode == "lead" and k))
                and any(c["status"] in ("pending", "distinct") for c in ch)
            ):
                self.add(
                    Request(
                        p,
                        "refine",
                        q.risk,
                        2 if not score[0] else 1,
                        q.novel,
                        idx,
                        k > 0 or not score[0],
                        j,
                    )
                )
        self.options[p] = sorted(self.options[p], reverse=True)[:4]
        self.chosen[p] = self.options[p][0][1] if self.options[p] else None
        if self.mode == "lead":
            self.options[p] = self.options[p][:1]
        log["leader"] = self.chosen[p]

    def ledger(self):
        picked = {}
        parents = {}
        occupied = set()
        for _score, idx, _j, ch in sorted(
            [a for group in self.options.values() for a in group], reverse=True
        ):
            site = self.log[idx - 1]["site"]
            if site in parents or any(c["p"] in picked or set(c["sources"]) & occupied for c in ch):
                continue
            parents[site] = idx
            for c in ch:
                picked[c["p"]] = {**c, "credit": idx}
                occupied.update(c["sources"])
        return picked


class Graph:
    def __init__(self, x):
        self.x = x

    def get(self, ij, *_):
        i, j = ij
        w = self.x.surface[j] - self.x.surface[i]
        return self.x.term[j] + 350000 + round(2500 * (w - 11) ** 2) + round(110000 * max(0, 4 - w))


def prepare(x, settings):
    from .acoustics import explicit, lexical_cost

    x.options = settings
    local = {}
    d = read(Path("text") / (x.w + ".json.gz"))
    assert d["text"] == x.text
    x.scores = {}
    x.term = {}
    x.conflict = {}
    x.suspect = set()
    x.hard = set()
    x.phrase = {}
    x.defend = {}
    x.clash = set()
    x.surface = [0] * (x.N + 1)
    for a in regex.finditer("\\X", x.text):
        w = 0.5 if unicodedata.east_asian_width(a.group()[0]) in ("Na", "N", "H") else 1
        for i in range(a.start() + 1, a.end() + 1):
            x.surface[i] = x.surface[a.start()] + w
    for e in x.events:
        if e["M"] or e["over"]:
            x.suspect.update(e["both"] or (e["local"] if e["over"] else []))
    for p in range(1, x.N):
        if any(v[2] for v in x.flank.get(p, [])):
            x.suspect.add(p)
        z = x.Z[p]
        cross = x.join.get(p)
        if z["q"] >= 800 and z["g"] >= 650 and (not cross):
            x.hard.add(p)
        m = settings["mark"]
        o = local.get(p, {})
        s = d["scores"][str(p)]
        token = s if settings["token"] == "full" else o
        ins = token.get("inside", 0) if token.get("available") else 0
        use = m == "full" or (m == "fill" and x.edges.get(p) in ("pause", "review"))
        v = s if use else o
        seen = bool(m != "none" and v.get("usable", v.get("available")))
        L = v["L"] if seen else None
        x.scores[p] = dict(
            L=L,
            available=seen,
            inside=ins,
            source="none" if m == "none" else "full" if use else "local",
        )
        word = lexical_cost(x.text, p)
        P = explicit(x.text, p)
        x.term[p] = (
            0
            if p in x.turns
            else sum(
                round(a * 1000000.0)
                for a in [
                    0.45,
                    -0.95 * (L or 0),
                    0.65 * ins,
                    1.4 * word,
                    -0.25 * min(1, z["q"] / 400),
                    -0.06 * z["J"],
                    -0.16 * P,
                ]
            )
        )
        if p not in x.legal:
            continue
        gap = p in x.edges or p in x.hard or max(z["g"], z["q"]) >= 350
        if gap and seen and (L <= -0.6) and (ins or cross):
            x.conflict[p] = "joined"
        elif not gap and seen and (L >= 0.6):
            x.conflict[p] = "break"
    x.term[x.N] = 0
    peaks = {i for i, s in x.scores.items() if s["available"] and s["L"] >= 0.6 and (i in x.legal)}
    for p in x.legal:
        if (
            p not in peaks
            and (p in x.edges or max(x.Z[p]["q"], x.Z[p]["g"]) >= 350)
            and any(i in peaks for i in range(p - 2, p + 3))
        ):
            x.conflict.setdefault(p, "shift")
    for o in x.obs.values():
        if o["src"] != "moss" or o["ambiguous"] or (not o["indices"]):
            continue
        for i in o["indices"]:
            x.phrase.setdefault(i, []).append((o["a"], o["b"]))
    for i, (a, b) in enumerate(x.T):
        if not lexical(x.text[i]) or b <= a or x.voice[i]:
            continue
        votes = x.phrase.get(i, [])
        if (
            votes
            and all((e <= a - 300 or u >= b + 300 for u, e in votes))
            and (i in x.head or i in x.tail)
        ):
            x.clash.add(i)
            continue
        x.defend[i] = (a, b)
    x.graph = Graph(x)
