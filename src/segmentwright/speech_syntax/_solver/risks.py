from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

from .profile import profile


class Signal(NamedTuple):
    p: int
    left: int
    right: int
    why: str
    kind: str
    tier: int
    level: int = 0
    retry: bool = False
    pair: tuple = ()

    @property
    def identity(self):
        return (self.kind, self.why, self.left, self.right)


@dataclass
class Index:
    pauses: dict
    cuts: dict
    clocks: dict
    pairs: dict
    trusted: set
    evidence: dict


def _lexical_bounds(x):
    start = 0
    bounds = {}
    for r in range(1, x.N + 1):
        if r < x.N and x.scores[r]["inside"] and (r not in x.turns):
            continue
        for p in range(start + 1, r):
            bounds[p] = (start, r)
        start = r
    return bounds


def _observations(x):
    adjacent = defaultdict(set)
    witness = defaultdict(list)
    isolated = defaultdict(set)
    for o in x.obs.values():
        if not o["indices"] or o["ambiguous"]:
            continue
        ids = sorted(set(o["indices"]))
        left_index, r = (ids[0], ids[-1] + 1)
        exact = {tuple(t) for t in o["matches"]}
        for a, p in exact:
            if (a - 1, p - 1) in exact:
                adjacent[p].add(o["src"])
        if o["left"] and o["right"] and (len(ids) == r - left_index):
            isolated[left_index, r].add(o["src"])
        for i in ids:
            witness[i].append((o["a"], o["b"]))
    return (adjacent, witness, isolated)


def catalog(x):
    adjacent, witness, isolated = _observations(x)
    token = _lexical_bounds(x)
    cuts, pauses, clocks, pairs, evidence = ({}, {}, {}, {}, {})
    trusted = {i for keys, spans in x.raw["fixed_support"] if spans for i in keys if x.voice[i]}
    holes = sorted(x.holes)
    hstart = [a for a, _ in holes]
    hend = []
    for _, b in holes:
        hend.append(max(b, hend[-1] if hend else b))

    def hole(a, b):
        k = bisect_left(hstart, b)
        return k and a < b and (hend[k - 1] > a)

    for p in sorted(x.legal - x.turns):
        z = x.Z[p]
        left_index, r = token.get(p, (p - 1, p + 1))
        gap, quiet = (z["g"], z["q"])
        a, b = x.bounds(p)
        score = x.scores[p]
        lang = score["L"] if score["available"] else None
        neg = lang is not None and lang <= -0.6
        inside = p in token
        middle = adjacent.get(p, set())
        strict = len(middle) >= 2
        tight = strict and (inside or neg) and (max(gap, quiet) < 350)
        if inside or neg or strict or (x.conflict.get(p) == "joined"):
            tier = 2 if tight or (middle and (inside or neg)) else 1
            why = "inside_token" if inside else "phrase_cut"
            cuts[p] = Signal(p, left_index, r, why, "cut", tier, int(tight))
        fl = x.flank.get(p, ())
        direct = any(v[2] and v[-1] for v in fl)
        contrary = any(not v[2] for v in fl)
        missing = not (x.voice[p - 1] and x.voice[p])
        if direct or p in x.suspect:
            pauses[p] = Signal(
                p,
                p - 1,
                p + 1,
                "channel_conflict" if contrary else "channel_change",
                "owner",
                2 if direct and (not contrary) else 1,
                0,
                missing,
            )
        elif p in x.hard or x.conflict.get(p) == "break":
            pauses[p] = Signal(
                p,
                p - 1,
                p + 1,
                "gap_inside" if p in x.hard else "language_break",
                "clock" if p in x.hard else "owner",
                1,
                0,
                missing,
            )
        unmatched = hole(a, b)
        if (
            p in x.clash
            or p - 1 in x.clash
            or (gap >= 650 and quiet < 350)
            or unmatched
            or (p in x.hard and missing)
        ):
            why = "hole" if unmatched else "alignment"
            clocks[p] = Signal(
                p, p - 1, p + 1, why, "clock", 2 if missing or middle or unmatched else 1, 0, True
            )
        if p in cuts or p in pauses or p in clocks:
            evidence[p] = {
                "sources": sorted(middle),
                "inside": inside,
                "direct": direct,
                "contrary": contrary,
                "gap": gap,
                "quiet": quiet,
                "lang": lang,
            }
    for i, windows in witness.items():
        a, b = x.T[i]
        if b <= a or any((s < b and a < e for s, e in windows)):
            continue
        for p in (i, i + 1):
            if p in x.legal and p not in x.turns:
                clocks[p] = Signal(p, p - 1, p + 1, "window_miss", "clock", 2, 0, True)
    for m in x.middle:
        i, j = (m["i"], m["j"])
        if not (
            i < j
            and i in x.legal
            and (j in x.legal)
            and (m["paired"] or m["separate"] or m["detached"])
        ):
            continue
        center = {
            x.obs[key]["src"]
            for key in m["middle"]
            if key in x.obs
            and (not x.obs[key]["ambiguous"])
            and x.obs[key]["indices"]
            and (min(x.obs[key]["indices"]) >= i)
            and (max(x.obs[key]["indices"]) < j)
        }
        center.update(isolated.get((i, j), ()))
        paired = m["paired"] or m["detached"]
        missing = any(not x.voice[t] for t in (i - 1, i, j - 1, j))
        s, e = m["raw"]
        a, b = m["adjacent"]
        autonomous = bool(center and s < e and (a <= s) and (e <= b))
        tier = 2 if paired or len(center) > 1 or autonomous else 1
        value = (tier, bool(paired), autonomous, missing)
        pairs[i, j] = max(value, pairs.get((i, j), value))
    for (i, j), src in isolated.items():
        if i in x.legal and j in x.legal and (i in pauses or j in pauses) and ((i, j) not in pairs):
            if i in x.turns and j in x.turns:
                continue
            pairs[i, j] = (2 if len(src) > 1 else 1, False, False, False)
    for i, j in sorted(getattr(x, "pairs20", ())):
        if i in x.legal and j in x.legal and (i < j):
            pairs[i, j] = (3, True, True, False)
    return Index(pauses, cuts, clocks, pairs, trusted, evidence)


def _locate(n, path):
    loc = [None] * n
    for c in path:
        loc[c.l : c.r] = [c] * (c.r - c.l)
    return loc


def _coverage(c, parts):
    return sum((max(0, min(b, c.e) - max(a, c.s)) for a, b in parts))


def _voice_signals(x, idx, path, loc):
    for i in sorted(idx.trusted):
        if _coverage(loc[i], x.voice[i]):
            continue
        c = loc[i]
        p = c.l if x.voice[i][-1][1] <= c.s else c.r
        if not 0 < p < x.N:
            p = c.r if p == 0 else c.l
        if not 0 < p < x.N:
            p = min(x.legal | x.turns, key=lambda t: (abs(i - t), t), default=0)
        yield Signal(p, i, i + 1, "support_invisible", "clock", 3, 2, True)
    for p in sorted(x.turns):
        prev, following = (loc[p - 1], loc[p])
        if prev == following:
            if prev.b != p:
                yield Signal(p, p - 1, p + 1, "confirmed_turn_joined", "owner", 3, 2)
            elif x.voice[p] and x.voice[p][0][0] - prev.s > 650:
                yield Signal(p, p - 1, p + 1, "reaction_early", "clock", 1)
            continue
        if (
            x.voice[p]
            and _coverage(prev, x.voice[p])
            or (x.voice[p - 1] and _coverage(following, x.voice[p - 1]))
        ):
            yield Signal(p, p - 1, p + 1, "other_voice_exposed", "clock", 3, 1)


def _signals(x, idx, path):
    edge = {p for c in path for p in (c.l, c.b, c.r)}
    loc = _locate(x.N, path)
    seen = {}

    def add(z):
        k = z.identity
        if k not in seen or z.level > seen[k].level:
            seen[k] = z

    for z in _voice_signals(x, idx, path, loc):
        add(z)
    same = getattr(x, "same20", ())
    for p, z in idx.pauses.items():
        if p not in edge and p not in same:
            add(z)
    for p, z in idx.cuts.items():
        if p in edge:
            add(z)
    for p, z in idx.clocks.items():
        if p in edge or p in idx.pauses or z.why == "hole":
            add(z)
    for (i, j), (tier, paired, autonomous, missing) in idx.pairs.items():
        if i in edge and j in edge:
            continue
        for p in (i, j):
            if p in edge or p in x.turns or p in same:
                continue
            direct = any(f[2] and f[-1] for f in x.flank.get(p, ()))
            contrary = any(not f[2] for f in x.flank.get(p, ()))
            certified = bool(
                tier == 3 or (paired and autonomous and direct and (not contrary) and (not missing))
            )
            why = "attached_left" if p == i else "attached_right"
            add(
                Signal(
                    p,
                    i,
                    j,
                    why,
                    "owner",
                    3 if certified else tier,
                    2 if certified else 0,
                    missing,
                    (i, j),
                )
            )
    return seen


def inspect_path(x, idx, path, previous=None):
    old = _signals(x, idx, previous) if previous is not None else {}
    out = defaultdict(list)
    for sig in _signals(x, idx, path).values():
        if 0 < sig.p < x.N:
            out[sig.p].append(sig)
    risks = {}
    for p, items in sorted(out.items()):
        items.sort(key=lambda z: (-z.tier, -z.level, not z.pair, z.right - z.left, z.left, z.why))
        best = items[0]
        pair = next((z.pair for z in items if z.pair), ())
        kinds = {z.kind for z in items}
        risks[p] = dict(
            tier=best.tier,
            why=sorted({z.why for z in items}),
            kind=best.kind if len(kinds) == 1 else "mixed",
            left=pair[0] if pair else best.left,
            right=pair[1] if pair else best.right,
            pair=list(pair),
            new=previous is not None and any(z.identity not in old for z in items),
            hard=any(z.level == 2 for z in items),
            retry=any(z.retry for z in items),
        )
    return risks


def _valid(x, path, dim):
    width, height = map(int, dim.split("x"))
    layout = profile(x.w)
    cur = last = 0
    for c in path:
        if not (cur == c.l < c.r <= x.N and last <= c.s < c.e <= x.D):
            return "range"
        minimum = max(layout.min_ms, layout.ms_per_char * (c.r - c.l))
        if not minimum <= c.e - c.s <= layout.max_ms:
            return "exposure"
        if c.b and (height < 2 or not c.l < c.b < c.r):
            return "line"
        if any(p in x.turns and p != c.b for p in range(c.l + 1, c.r)):
            return "speaker_turn"
        mark = c.b in x.turns
        for a, b in [(c.l, c.b), (c.b, c.r)] if c.b else [(c.l, c.r)]:
            extra = 2 if mark and (not x.text[a:b].startswith("- ")) else 0
            if b - a + extra > width:
                return "width"
        cur, last = (c.r, c.e)
    return "" if cur == x.N else "missing"


def _extent(before, after):
    outside = set(before) ^ set(after)
    if not outside:
        return []
    affected = []
    for path in (before, after):
        for k, c in enumerate(path):
            if c in outside:
                affected.append((path[max(0, k - 1)].l, path[min(len(path) - 1, k + 1)].r))
    intervals = []
    for left_index, r in sorted(affected):
        if intervals and left_index <= intervals[-1][1]:
            intervals[-1][1] = max(r, intervals[-1][1])
        else:
            intervals.append([left_index, r])
    return intervals


def guard(x, idx, alternatives, prior, dim):
    if not alternatives:
        raise ValueError("no solved candidate")
    paths = [v["path"] for v in alternatives]

    def order(i):
        v = alternatives[i]
        return (v["joint"], i != prior, v.get("acoustic", 0), tuple(v["path"]), i)

    ranked = sorted(range(len(paths)), key=order)
    winner = ranked[0]
    invalid = [_valid(x, path, dim) for path in paths]
    good = [i for i in ranked if not invalid[i]]
    if not good:
        raise ValueError(("no valid path", dim, invalid))
    if prior is not None and invalid[prior]:
        raise ValueError(("invalid revalidated prior", dim, invalid[prior]))
    base = prior if prior is not None else good[0]
    signals = [_signals(x, idx, p) if not invalid[i] else {} for i, p in enumerate(paths)]
    risks = [{k: z for k, z in group.items() if z.level} for group in signals]
    keys = [set(group) for group in risks]

    def dominates(i, j):
        return keys[i] < keys[j]

    veto = []
    changes = []
    for i, r in enumerate(risks):
        new = keys[i] - keys[base]
        lost = keys[base] - keys[i]
        cause = invalid[i]
        if not cause and prior is not None and new:
            cause = "exclusion" if any(r[k].level == 2 for k in new) else "defer"
        veto.append(cause)
        shifted = [
            [signals[base][k].p, signals[i][k].p, k[1]]
            for k in sorted(set(signals[base]) & set(signals[i]))
            if signals[base][k].p != signals[i][k].p
        ]
        changes.append(
            dict(
                new=[list(k) for k in sorted(new)],
                lost=[list(k) for k in sorted(lost)],
                shifted=shifted,
                warning_add=len(set(signals[i]) - set(signals[base]) - new),
                warning_drop=len(set(signals[base]) - set(signals[i]) - lost),
                count=len(r),
                warnings=len(signals[i]) - len(r),
                region=_extent(paths[base], paths[i]),
            )
        )
    safe = [i for i in good if not veto[i]]

    def count(i):
        return (sum(z.level == 2 for z in risks[i].values()), len(keys[i]))

    if prior is None:
        selected = min(safe, key=lambda i: (count(i), order(i)))
        reason = "no_compatible_prior"
    else:
        active = [i for i in safe if not any(dominates(j, i) for j in safe)]
        selected = min(active, key=lambda i: (count(i), order(i)))
        if selected == prior and winner != prior:
            reason = "retained_for_damage" if veto[winner] else "retained_by_price_or_tie"
        elif selected == prior:
            reason = "incumbent"
        elif dominates(selected, prior):
            reason = "fewer_supported_risks"
        else:
            reason = "equivalent_risk"
    return (
        selected,
        dict(
            winner=winner,
            previous=prior,
            selected=selected,
            kept_reason=reason,
            veto=veto,
            risks=changes,
        ),
    )
