import unicodedata
from bisect import bisect_left as bl
from bisect import bisect_right as br
from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np
import regex


def both(a, b):
    return "?" if a is None or b is None else "S" if a == b else "D"


def combine(values):
    possible = set(values) - {"?"}
    return "?" if not possible else next(iter(possible)) if len(possible) == 1 else "X"


def chars(t):
    return [
        (c, m.start(), m.end())
        for m in regex.finditer("\\X", t)
        for c in unicodedata.normalize("NFKC", m[0]).casefold()
        if unicodedata.category(c)[0] in "LNS"
    ]


def align(src, dst):

    def table(x, y):
        p = [[0] * (len(y) + 1)]
        for i, ch in enumerate(x, 1):
            left_index = [i]
            q = p[-1]
            for j, t in enumerate(y):
                left_index.append(min(left_index[-1] + 1, q[j + 1] + 1, q[j] + (ch != t)))
            p.append(left_index)
        return p

    m, n = (len(src), len(dst))
    a = table(src, dst)
    b = table(src[::-1], dst[::-1])
    best = min(a[-1])
    result = []
    for i, ch in enumerate(src):
        pick = set()
        for j in range(n + 1):
            if a[i][j] + 1 + b[m - 1 - i][n - j] == best:
                pick.add(None)
            if j < n and a[i][j] + (ch != dst[j]) + b[m - 1 - i][n - j - 1] == best:
                pick.add(j if ch == dst[j] else None)
        result.append((next(iter(pick)) if len(pick) == 1 else None, len(pick) > 1))
    return (result, best)


def strong(q, n):
    order = q.argsort()
    return (
        int(order[-1])
        if n >= 10 and q[order[-1]] >= 0.28 and (q[order[-1]] - q[order[-2]] >= 0.12)
        else None
    )


def union(spans):
    val = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if val and a <= val[-1][1]:
            val[-1][1] = max(b, val[-1][1])
        else:
            val.append([a, b])
    return val


def gap(vad, a, b):
    cursor = a
    silent = []
    for left_index, r in vad:
        if r <= a:
            continue
        if left_index >= b:
            break
        if cursor < left_index:
            silent.append(left_index - cursor)
        cursor = max(cursor, r)
    if cursor < b:
        silent.append(b - cursor)
    return dict(
        gap=b - a,
        quiet=sum(silent),
        longest=max(silent, default=0),
        active=max(0, b - a) - sum(silent),
    )


class Index:
    def __init__(self, x, observations):
        self.w = x.w
        self.D = x.D
        self.text = x.text
        self.stats = Counter()
        self.legal = {
            p
            for p in x.legal
            if not any(unicodedata.category(c) == "Cc" for c in x.text[p - 1 : p + 1])
        }
        self.turns = set(x.turns)
        self.stats.update(legal=len(x.legal), common=len(self.legal), turns=len(x.turns))
        vad, self.tokens, self.moss, calls = observations
        self.vad = union(vad)
        self.vstarts = [v[0] for v in self.vad]
        self.vends = [v[1] for v in self.vad]
        self.I, self.J, self.L, self.R, _ = map(list, zip(*self.tokens, strict=False))
        self.mask = np.zeros((x.D + 9) // 10 + 1, dtype=bool)
        for a, b in self.vad:
            self.mask[round(a / 10) : round(b / 10)] = True
        self.calls = {}
        self.nruns = []
        for base, arr in sorted(calls.items()):
            z = arr.astype("d")
            mask = self.mask[base // 10 : base // 10 + len(z)]
            assert len(z) == len(mask)
            sums = [
                np.cumsum(np.pad(t, [(1, 0), (0, 0)]), axis=0)
                for t in (z * mask[:, None], z, z >= 0.28)
            ]
            self.calls[base] = sums
            means = (sums[0][10:] - sums[0][:-10]) / 10
            labels = np.argmax(means, axis=1)
            mx = np.sort(means, axis=1)
            labels[(mx[:, -1] < 0.28) | (mx[:, -1] - mx[:, -2] < 0.12)] = -1
            labels[(sums[2][10:] - sums[2][:-10] >= 5).sum(axis=1) > 1] = -2
            labels[np.convolve(mask.astype("i"), np.ones(10, dtype="i"), "valid") < 10] = -1
            for a, b in pairwise(np.r_[0, np.where(np.diff(labels))[0] + 1, len(labels)].tolist()):
                self.nruns.append(
                    [base + 10 * a, min(x.D, base + 10 * b + 90), base, int(labels[a])]
                )
        self.cum = np.cumsum(np.r_[0, self.mask.astype(int)])
        self.winend = [w["end_sample"] // 16 for w in self.moss]
        self.projections = {}
        self.edges = defaultdict(list)
        self.spans = defaultdict(list)
        self.pairs = defaultdict(list)
        self.events = []
        self.sites = {}
        self.barrier = defaultdict(list)
        self.one = defaultdict(list)
        self._project(x)
        self.stats.update(
            windows=len(self.moss),
            tokens=len(self.tokens),
            segments=len(self.projections),
            runs=len(self.nruns),
            events=len(self.events),
        )

    def activity(self, a, b):
        return gap(self.vad[br(self.vends, a) : bl(self.vstarts, b)], a, b)

    def token(self, p):
        i = br(self.J, p) - 1
        j = bl(self.I, p)
        return (self.R[i], self.L[j]) if i >= 0 and j < len(self.I) and (i + 1 == j) else None

    def position(self, i):
        while i < len(self.text) and (not chars(self.text[i])):
            i += 1
        return i

    def _project(self, x):
        for w in self.moss:
            chain = []
            u, v = (w["start_sample"] // 16, w["end_sample"] // 16)
            lo, hi = (br(self.R, u), bl(self.L, v))
            ix = max(0, min(len(self.tokens) - 1, lo - 1))
            jx = max(0, min(hi, len(self.tokens) - 1))
            left_index = self.I[ix]
            r = self.J[jx]
            dest = [
                (c, left_index + i, left_index + j) for c, i, j in chars(self.text[left_index:r])
            ]
            query = []
            bounds = []
            for seg in w["segments"]:
                new = chars(seg["text"])
                bounds.append((len(query), len(query) + len(new)))
                query.extend((c for c, _, _ in new))
            matches, cost = align(query, [c for c, _, _ in dest])
            self.stats["cells"] += 2 * (1 + len(query)) * (len(dest) + 1)
            for n, (s, (i, j)) in enumerate(zip(w["segments"], bounds, strict=False)):
                oid = f"moss{w['j']}.{n}"
                a, b = (round(s["start_ms"]), round(s["end_ms"]))
                channel = s["channel"]
                obs = x.obs.get(oid)
                if obs:
                    assert [a, b, channel, s["text"]] == [
                        obs[z] for z in ("a", "b", "speaker", "text")
                    ]
                hits = [dest[q] for q, _ in matches[i:j] if q is not None]
                flags = []
                if not hits:
                    flags.append("missing")
                if not i < j or matches[i][0] is None or matches[j - 1][0] is None:
                    flags.append("loose")
                if a <= u or b >= v:
                    flags.append("window")
                if any((same for _, same in matches[i:j])):
                    flags.append("tie")
                if len(hits) < j - i:
                    flags.append("partial")
                if (
                    chain
                    and a < chain[-1]["b"]
                    or (n + 1 < len(bounds) and b > round(w["segments"][n + 1]["start_ms"]))
                ):
                    flags.append("overlap")
                left = right = None
                if hits:
                    left = hits[0][1]
                    right = self.position(hits[-1][2])
                    ss = br(self.J, left)
                    ee = bl(self.I, right)
                    if ee - ss <= 1:
                        flags.append("single")
                    if (
                        not ss < ee
                        or ss >= len(self.tokens)
                        or self.R[ee - 1] <= a
                        or (self.L[ss] >= b)
                    ):
                        flags.append("drift")
                good = not set(flags).difference(("partial",))
                row = dict(
                    id=oid, i=left, j=right, a=a, b=b, channel=channel, flags=flags, good=good
                )
                self.projections[oid] = row
                chain.append(row)
                if good:
                    self._accept(row, "moss")
            for mid in chain:
                if mid["i"] is not None:
                    continue
                for pos in range(
                    max(0, bl(self.R, mid["a"]) - 1), min(len(self.I) - 1, br(self.L, mid["b"]))
                ):
                    boundary = self.I[pos + 1]
                    if self.R[pos] <= mid["a"] < mid["b"] <= self.L[pos + 1]:
                        self.barrier[boundary].append(mid["id"])
            for left, right in pairwise(chain):
                if left["b"] <= right["a"]:
                    relation = both(left["channel"], right["channel"])
                    for t, p in [(left, left["j"]), (right, right["i"])]:
                        if t["good"] and p in self.legal:
                            self.one[p].append(
                                (left["id"], right["id"], relation, left["b"], right["a"])
                            )
                if not left["good"] or not right["good"] or left["j"] != right["i"]:
                    continue
                self.pairs[left["j"]].append(
                    (
                        left["id"],
                        right["id"],
                        both(left["channel"], right["channel"]),
                        left["b"],
                        right["a"],
                    )
                )
        for obs in x.obs.values():
            if obs["src"] != "cohere" or not obs["indices"] or obs["ambiguous"]:
                continue
            row = dict(
                id=obs["id"],
                a=obs["a"],
                b=obs["b"],
                i=min(obs["indices"]),
                j=self.position(max(obs["indices"]) + 1),
            )
            self._accept(row, "cohere", obs["left"], obs["right"])

    def _accept(self, row, src, left=True, right=True):
        i, j = (row["i"], row["j"])
        if left:
            self.edges[i].append((src, "start", row["a"], row["id"]))
        if right:
            self.edges[j].append((src, "end", row["b"], row["id"]))
        if left and right:
            self.spans[i, j].append((src, row["a"], row["b"], row["id"]))

    def _channels(self, intervals):
        left = min((a for a, b in intervals))
        right = max((b for a, b in intervals))
        mm = {}
        nn = {}
        rr = {}
        over = False
        steps = 0
        for w in self.moss[bl(self.winend, right) :]:
            if w["start_sample"] > 16 * left:
                break
            if w["end_sample"] < 16 * right:
                continue
            picks = []
            for a, b in intervals:
                pieces = defaultdict(list)
                for t in w["segments"]:
                    steps += 1
                    if t["channel"] is not None:
                        u = max(a, t["start_ms"])
                        v = min(b, t["end_ms"])
                        if u < v:
                            pieces[t["channel"]].append((u, v))
                poss = [
                    c
                    for c, parts in pieces.items()
                    if 2 * sum((v - u for u, v in union(parts))) >= b - a
                ]
                picks.append(poss[0] if len(poss) == 1 else None)
            mm[str(w["j"])] = picks
        for base, sums in self.calls.items():
            if left < base or right > base + 10 * (len(sums[0]) - 1):
                continue
            peak = []
            raw = []
            for a, b in intervals:
                steps += 1
                i, j = (round(a / 10), round(b / 10))
                v = int(self.cum[j] - self.cum[i])
                n = j - i
                i -= base // 10
                j -= base // 10
                s = [(z[j] - z[i]) / max(1, num) for z, num in zip(sums, [v, n, n], strict=False)]
                peak.append(strong(s[0], v))
                raw.append(strong(s[1], n))
                if n >= 10 and (s[2] >= 0.5).sum() > 1:
                    over = True
            nn[str(base)] = peak
            rr[str(base)] = raw

        def votes(d):
            return {k: "".join((both(a, b) for a, b in pairwise(v))) for k, v in d.items()}

        return (votes(mm), votes(nn), votes(rr), bool(over), steps)

    def _site(self, x, p):
        z = x.Z[p]
        corrected = list(x.bounds(p))
        token = self.token(p)
        fixed = list(token or corrected)
        a, b = fixed
        if token:
            span = [(max(0, a - 320), a), (b, min(b + 320, self.D))]
            vm, vn, vr, over, steps = self._channels(span)
            self.stats["channel_steps"] += steps
            m = combine(vm.values())
            n = combine(vn.values())
            raw = combine(vr.values())
        else:
            m = n = raw = "?"
            over = False
        pairs = self.pairs[p]
        phrase = combine(q[2] for q in self.one[p])
        rel = combine((m, n, phrase))
        anchors = sorted(self.edges.get(p, ()))
        if pairs:
            pair = min(pairs, key=lambda q: abs(q[3] - a) + abs(q[4] - b))
            voice = list(pair[3:5])
        else:
            ll = br(self.vends, a)
            rr = bl(self.vstarts, b)
            voice = [a, b]
            if (
                ll
                and rr < len(self.vstarts)
                and (a - self.vends[ll - 1] <= 320)
                and (self.vstarts[rr] - b <= 320)
            ):
                voice = [self.vends[ll - 1], self.vstarts[rr]]
        flags = list(x.join.get(p, ()))
        src = set([k for t, k in [(m, "moss"), (n, "nemo"), (phrase, "phrase")] if t in "DX"])
        if flags and src:
            src.update("join-" + k for k in flags)
        return dict(
            p=p,
            token=list(token) if token else None,
            corrected=corrected,
            voice=voice,
            m=m,
            n=n,
            nraw=raw,
            phrase=phrase,
            relation=rel,
            sources=sorted(src),
            anchors=anchors,
            gapped=self.barrier.get(p, []),
            overlap=over or b < a,
            J=z["J"] if fixed == [z["l"], z["r"]] else None,
            **self.activity(a, b),
        )

    def _emit(self, i, j, a, b, kind, priority, sources, **kw):
        if i == j and (i not in self.legal or i in self.turns):
            return
        if i != j and (
            i not in self.legal
            or j not in self.legal
            or i >= j
            or any(i < p < j for p in self.turns)
            or ({i, j} <= self.turns)
        ):
            return
        keys = sorted(set(sources))
        key = f"{self.w}.{kind}.{i}.{j}.{a}.{b}"
        self.events.append(
            dict(
                id=key,
                i=i,
                j=j,
                a=a,
                b=b,
                kind=kind,
                priority=priority,
                no_text=kind == "no_text",
                sources=keys,
                steps=0,
                **kw,
            )
        )

    def _index(self, x):
        for p in sorted(self.legal):
            t = self.sites[p] = self._site(x, p)
            if p in self.turns:
                continue
            a, b = t["token"] or t["corrected"]
            disagreement = any(q in "DX" for q in (t["m"], t["n"], t["phrase"]))
            if disagreement:
                join = bool(x.join.get(p))
                direct = bool(t["anchors"])
                priority = (
                    0
                    if t["relation"] == "X" or (join and direct)
                    else 2
                    if t["m"] != t["phrase"]
                    else 3
                )
                self._emit(p, p, a, b, "edge", priority, t["sources"], J=t["J"])
            elif p in x.conflict and t["gap"] >= 350 and (p in x.suspect):
                self._emit(p, p, a, b, "edge", 4, ["clock-conflict"], J=t["J"])
            if t["gap"] >= 600 and t["active"] > 0:
                vids = [
                    (u, v) for u, v in self.vad[bl(self.vstarts, a) : br(self.vstarts, b)] if v <= b
                ]
                if not vids:
                    self._emit(
                        p,
                        p,
                        a,
                        b,
                        "no_text",
                        1 if t["gapped"] else 4,
                        ["vad", "token"],
                        isolated=False,
                        moss_missing=t["gapped"],
                    )
        null = set()
        middle = defaultdict(list)
        for a, b in self.vad:
            start = br(self.R, a)
            stop = bl(self.L, b)
            if start >= stop:
                ix = min(
                    self.legal - self.turns,
                    key=lambda p: (
                        abs(self.sites[p]["corrected"][0] + self.sites[p]["corrected"][1] - a - b),
                        p,
                    ),
                    default=None,
                )
                if ix is not None:
                    null.add((ix, a, b))
            else:
                i, j = (self.I[start], self.position(self.J[stop - 1]))
                if i in self.legal and j in self.legal:
                    middle[i, j].append(("vad", a, b, f"vad{a}.{b}"))
        for p, a, b in sorted(null):
            self._emit(
                p,
                p,
                a,
                b,
                "no_text",
                1,
                ["vad"],
                isolated=True,
                moss_missing=self.barrier.get(p, []),
            )
        for s in x.middle:
            if s["separate"] or s["paired"] or s["detached"]:
                middle[s["i"], s["j"]].append(("ordered", *s["raw"], f"ordered{s['i']}.{s['j']}"))
        for (i, j), fs in self.spans.items():
            if not (i in self.legal and j in self.legal):
                continue
            for source, a, b, oid in fs:
                if source == "moss" or (i, j) in middle:
                    middle[i, j].append((source, a, b, oid))
        for a, b, base, label in self.nruns:
            if label < 0:
                continue
            start = br(self.R, a)
            stop = bl(self.L, b)
            if start >= stop:
                continue
            i, j = (self.I[start], self.position(self.J[stop - 1]))
            if (
                i in self.legal
                and j in self.legal
                and (self.sites[i]["n"] == "D")
                and (self.sites[j]["n"] == "D")
            ):
                middle[i, j].append(("nemo", a, b, f"nemo{base}.{a}"))
        for (i, j), arr in sorted(middle.items()):
            if i not in self.legal or j not in self.legal:
                continue
            ca, cb = (self.sites[i], self.sites[j])
            a = (ca["token"] or ca["corrected"])[1]
            b = (cb["token"] or cb["corrected"])[0]
            if b <= a:
                continue
            eligible = [q for q in arr if min(q[2], b) - max(a, q[1]) > 0]
            if not eligible:
                continue
            rank = {"moss": 0, "ordered": 1, "vad": 2, "nemo": 3, "cohere": 4}
            prime = min(eligible, key=lambda q: (rank[q[0]], abs(a - q[1]) + abs(b - q[2]), q[3]))
            sources = [
                q
                for q in eligible
                if 2 * (min(q[2], prime[2]) - max(q[1], prime[1]))
                >= min(q[2] - q[1], prime[2] - prime[1])
            ]
            kinds = {q[0] for q in sources}
            if kinds == {"vad"} and (i, j) not in self.spans:
                continue
            self._emit(
                i,
                j,
                a,
                b,
                "middle",
                0 if "X" in (ca["relation"], cb["relation"]) else 1,
                kinds,
                voice=[prime[1], prime[2]],
                observations=[q[3] for q in sources],
            )
        self.events = sorted(
            {e["id"]: e for e in self.events}.values(),
            key=lambda e: (e["priority"], -len(e["sources"]), e["a"], e["i"], e["j"], e["id"]),
        )

    def review(self, e, mode=320):
        if str(mode).isdigit():
            mode = int(mode)
        assert mode in (160, 320, 640, "voice", "corrected"), mode
        w = mode if isinstance(mode, int) else 320
        i, j = (e["i"], e["j"])
        out = {k: e[k] for k in ("id", "i", "j", "a", "b", "no_text")}
        out.update(mode=mode, edges=[], steps=1)
        if e["no_text"]:
            out["voiced"] = self.activity(e["a"], e["b"])["active"] > 0
            out["missing_ids"] = list(e.get("moss_missing", []))
            out["isolated"] = e.get("isolated", False)
            return out
        sides = [self.sites[p] for p in ([i] if i == j else [i, j])]
        clocks = [
            list(t[mode] if isinstance(mode, str) else t["token"] or t["corrected"]) for t in sides
        ]
        a, b = clocks[0]
        c, d = clocks[-1]
        if i != j and mode == "voice":
            b, c = e["voice"]
            clocks[0][1] = b
            clocks[-1][0] = c
        spans = [(max(0, a - w), a), (d, min(self.D, d + w))]
        if mode == "voice":
            u = bl(self.vstarts, a) - 1
            v = br(self.vends, d)
            if u >= 0 and self.vends[u] >= a:
                spans[0] = (max(spans[0][0], self.vstarts[u]), a)
            if v < len(self.vad) and self.vstarts[v] <= d:
                spans[-1] = (d, min(spans[-1][1], self.vends[v]))
        if i != j and c > b:
            spans.insert(1, (b, c))
        elif i != j:
            spans.insert(1, (b, b))
        vm, vn, vr, over, steps = self._channels(spans)
        out.update(steps=steps + 1, intervals=spans, m_votes=vm, n_votes=vn, nraw_votes=vr)
        for k, (t, (a, b)) in enumerate(zip(sides, clocks, strict=False)):
            p = t["p"]
            m, n, r = (combine(z[k] for z in arr.values()) for arr in (vm, vn, vr))
            phrase = t["phrase"]
            direct = combine(q[2] for q in self.pairs[p])
            rel = combine((m, n, phrase))
            flags = self.activity(a, b)
            limit = (
                self.activity(*spans[k])["active"] > 0
                and self.activity(*spans[k + 1])["active"] > 0
            )
            valid = bool(t["token"]) and (not (a > b or min(b, a) < 0 or max(a, b) > self.D))
            support = [
                (src, sign, rid)
                for src, sign, clock, rid in t["anchors"]
                if abs(clock - (b if sign == "start" else a)) < 480
            ]
            sources = {v[0] for v in support}
            paired = {v[1] for v in support} == {"start", "end"}
            paired = bool(paired or self.pairs[p])
            unique = bool(valid and paired)
            if i != j:
                unique = bool(unique and self.spans.get((i, j)))
            conflict = bool(over or b < a or (i != j and c <= clocks[0][1]))
            if t["gapped"]:
                unique = False
            voiced = bool(limit and ("moss" in sources or n != "?" or m != "?"))
            independent = bool(
                voiced
                and (paired and flags["longest"] > 0 or n == "D" or m == "D" or (phrase == "D"))
            )
            corroborated = bool(
                flags["longest"] > 0
                and paired
                or (n == "D" and sources)
                or ("cohere" in sources and (m == "D" or phrase == "D"))
            )
            split = bool(unique and independent and corroborated and (not conflict))
            turn = bool(
                split
                and n == "D"
                and (m == "D" or direct == "D")
                and (rel == "D")
                and (r not in ("S", "X"))
                and (not t["gapped"])
            )
            out["steps"] += len(t["anchors"]) + len(self.pairs[p]) + 2
            out["edges"].append(
                dict(
                    p=p,
                    left=a,
                    right=b,
                    m=m,
                    n=n,
                    nraw=r,
                    phrase=phrase,
                    relation=rel,
                    overlap=conflict,
                    unique=unique,
                    voiced=voiced,
                    independent=independent,
                    split=split,
                    turn=turn,
                    paired=paired,
                    token=t["token"],
                    sources=sorted(sources),
                    support=support,
                    direct=direct,
                    phrase_ids=[list(z[:2]) for z in self.one[p]],
                    unmapped_middle=t["gapped"],
                    m_votes={w: z[k] for w, z in vm.items()},
                    n_votes={w: z[k] for w, z in vn.items()},
                    **flags,
                )
            )
        assert out["steps"] <= 4096
        return out

    def finalize(self, x):
        """Index the confirmed turns and save the v2 snapshot's token continuity."""
        self.turns = set(x.turns)
        self._index(x)
        self.stats["events"] = len(self.events)
        x.continuous28 = frozenset(
            p
            for p, t in self.sites.items()
            if t["token"]
            and t["token"][0] == t["token"][1]
            and not t["overlap"]
            and not t["gapped"]
            and t["relation"] in ("?", "S")
            and "cohere" in x.join.get(p, ())
        )
