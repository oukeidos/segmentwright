"""Compare feasible local rewrites. Preserve protected turns and paid alternatives."""

import functools
import itertools
import time
from collections import Counter, defaultdict

import regex

from . import returns as nu
from . import syntax_graph as env45
from .admission import admit
from .boundaries import blocks
from .coverage import clock, safe
from .dependencies import member
from .profile import profile
from .syntax_candidates import enumerate_region
from .syntax_checks import cues
from .syntax_cue import Cue
from .syntax_graph import dims, edges, paid, read, root, shape, struct
from .unicode import View


def line_ranges(z):
    return {(a, b) for c in z for a, b in ([(c.l, c.b), (c.b, c.r)] if c.b else [(c.l, c.r)])}


def fast(z, rate):
    return sum(c.e - c.s for c in z if 4 * (c.e - c.s) < 5 * (c.r - c.l) * rate)


def partial(x, z):
    return {
        p for c in z for p in range(c.l, c.r) if any((c.s > a or c.e < b for a, b in x.voice[p]))
    }


def inventory(x, g, s, t, pay):
    active = set(tuple(z[1:4]) for z in g.arr[: len(g.active)])
    packs = {tuple(tuple(g.arr[j][1:4]) for j in ids) for ids in pay}
    old = [tuple(struct(o["path"])) for o in s["offers"]] + [tuple(struct(t))]
    keep = set().union(*old, *packs)
    locked = {0} | x.turns | x.hard | x.split21
    slots = defaultdict(list)
    for k in active - keep:
        if k[0] not in locked:
            slots[k[1]].append((g.arr[g.ids[k]][0] / (k[1] - k[0]), k))
    for a in slots.values():
        a.sort(reverse=True)
    assert all(admit(c, active, packs) for c in old)
    return (active, packs, old, slots)


def pool(w, x, g, t, words):
    from . import cost as cost19

    view = View(x.text, x.legal)
    fixed = blocks(x)
    events = []
    ev = nu.Evidence(x)
    pairs = set()
    for a, b, _, _ in ev.pairs():
        if (
            nu.known(a.get("speaker"))
            and nu.known(b.get("speaker"))
            and (a["speaker"] != b["speaker"])
            and a["indices"]
            and b["indices"]
        ):
            pairs.add((max(a["indices"]), min(b["indices"]), a["b"], b["a"]))
    named = defaultdict(list)
    other = set()
    obs = defaultdict(list)
    for r in x.obs.values():
        if r["src"] == "moss" and r.get("speaker") and r["indices"]:
            named[r["window"]].append(r)
        for p in r["indices"]:
            obs[p].append(r)
    for group in named.values():
        group.sort(key=lambda r: (r["a"], r["b"]))
        for a, b in zip(group, group[1:], strict=False):
            if a["speaker"] != b["speaker"]:
                other.add((max(a["indices"]), min(b["indices"])))

    def exposed(cuts):
        return {(a, b) for left_index, r in cuts for a, b in other if left_index <= a < b < r}

    @functools.lru_cache(None)
    def risk(p):
        a, b = (view.before(p), view.after(p))
        if a is None or b is None:
            return None
        ft = member(words, a, b)
        return 2 if ft[0] else int(any(ft))

    @functools.lru_cache(None)
    def gap(p):
        return x.T[view.after(p)][0] - x.T[view.before(p)][1]

    @functools.lru_cache(None)
    def price(k):
        return cost19.arc(g, *k)[0]

    sizes = Counter()
    for i, c in enumerate(t):
        for p in [c.b, c.r]:
            if p in fixed or not risk(p) or gap(p) > 0:
                continue
            a, b = (view.before(p), view.after(p))
            if not x.voice[a] or not x.voice[b]:
                continue
            if any((a == m and b == n and ev.near(p, u, v) for m, n, u, v in pairs)):
                continue
            if not any(
                not y["ambiguous"]
                and b in y["indices"]
                and all(
                    any((y["a"] < h and y["b"] > left_index for left_index, h in x.voice[q]))
                    for q in (a, b)
                )
                for y in obs[a]
            ):
                continue
            n = 1 if p == c.b else 2
            prev = t[i : i + n]
            ends = edges(prev)
            lines = line_ranges(prev)
            crowd = exposed(lines)
            twovoice = exposed([(k.l, k.r) for k in prev])
            lost = partial(x, prev)
            opts = []
            for seq, _, delta in enumerate_region(w, x, g, t, i, p):
                sizes["enumerated"] += 1
                now = edges(seq)
                add = now - ends
                if ends - now != {p} or len(add) > 1 or delta > 1000:
                    continue
                sizes["single"] += 1
                if any(risk(q) != 0 for q in add):
                    continue
                if any(c.b in x.split21 and (not any(z.b == c.b for z in prev)) for c in seq):
                    continue
                if any(
                    c.b in x.split21 and any(c.b == z.b and c.s < z.s for z in prev) for c in seq
                ):
                    continue
                line = line_ranges(seq)
                if any(
                    (
                        h - left_index == 1 or x.text[left_index:h].lstrip().startswith("- ")
                        for left_index, h in line - lines
                    )
                ):
                    continue
                if any(
                    (
                        not regex.search("[\\p{L}\\p{N}\\p{S}]", x.text[left_index:h])
                        for left_index, h in line
                    )
                ):
                    continue
                if exposed(line) - crowd or exposed([(k.l, k.r) for k in seq]) - twovoice:
                    continue
                if len(seq) == 2:
                    j = seq[0].r
                    if (
                        max(
                            abs(x.T[view.before(j)][1] - seq[0].e),
                            abs(x.T[view.after(j)][0] - seq[1].s),
                        )
                        > 120
                    ):
                        continue
                if not safe(x, seq, prev) or partial(x, seq) - lost:
                    continue
                costs = sum(price(shape(k)) for k in seq) - sum(price(shape(k)) for k in prev)
                inside = any(x.scores[q]["inside"] for q in add)
                key = (len(add), int(any(gap(q) <= 0 for q in add)), costs, delta)
                opts.append((key, len(opts), inside, seq))
                sizes["safe"] += 1
            if opts:
                events.append((-risk(p), i, n, p, sorted(opts)))
    return (sorted(events), sizes)


def protect59(x):
    people = defaultdict(lambda: defaultdict(set))
    for y in x.obs.values():
        if y["src"] == "moss" and nu.known(y.get("speaker")):
            people[y["window"]][y["speaker"]].update(y["indices"])
    crosses = defaultdict(set)
    for _window, group in people.items():
        for k, m in itertools.combinations(group.values(), 2):
            for a in k:
                crosses[a].update(i for i in m if i != a)
            for b in m:
                crosses[b].update(i for i in k if i != b)

    def simultaneous(seq):
        pairs = {}
        for left_index, r, start, end, b in seq:
            for i in range(left_index, r):
                for j in crosses.get(i, ()):
                    if i < j < r:
                        pairs[i, j] = (end - start, int(not i < b <= j))
        return pairs

    def valid(old, new):
        orig = simultaneous(old)
        return all(
            (
                pair in orig and dur <= orig[pair][0] and (line <= orig[pair][1])
                for pair, (dur, line) in simultaneous(new).items()
            )
        )

    def decline(grp, p, seq, prev, mode):
        if mode == "open" or grp == -2:
            return False
        add = edges(seq) - edges(prev)
        if not add:
            return False
        (q,) = add
        v = View(x.text, x.legal)
        if x.T[v.after(q)][0] > x.T[v.before(q)][1]:
            return False
        u = x.scores[p].get("L")
        h = x.scores[q].get("L")
        if u is None or h is None:
            return False
        if mode == "middle":
            return u >= 0 > h
        if mode == "half":
            return u - h >= 1
        if mode == "lower":
            return u > h
        raise ValueError(mode)

    return (valid, decline)


def run(w, ix, context, words):
    x, g, s, base, t, insert, ok, v, PAY = setup(w, ix)
    d = dims(w)[ix]
    time.perf_counter()
    active, packs, old, slots = inventory(x, g, s, t, PAY)
    st = time.perf_counter()
    events, sizes = pool(w, x, g, t, words)
    time.perf_counter() - st
    out = {"base": t}
    rows = []
    price = []
    rate = profile(w).ms_per_char
    valid, decline = protect59(x)
    for mode, when in [("middle", "first")]:
        name = mode + "-" + when
        allow = True
        protect = True
        z = t
        live = set(active)
        used = set()
        busy = set()
        joint = base["joint"]
        for phase in range(1 + allow):
            for grp, i, n, p, opts in events:
                if busy.intersection(range(i, i + n)):
                    continue
                j = next((h for h, u in enumerate(z) if u.l == t[i].l))
                prior = z[j - 1].e if j else 0
                u = z[j : j + n]
                assert u == t[i : i + n]
                for _key, _k, inside, raw in opts:
                    if inside != bool(phase):
                        continue
                    skip = decline(grp, p, raw, u, mode)
                    if when == "first" and skip:
                        continue
                    prefix, suffix = (z[:j], z[j + n :])
                    desired = struct(prefix + raw + suffix)
                    trial = set(live)
                    ex = []
                    if not admit(desired, trial, packs):
                        for c in raw:
                            arc = shape(c)
                            if arc in trial or c.r in used:
                                continue
                            drop = next(
                                (a for _, a in slots[c.r] if a in trial and a not in desired), None
                            )
                            if not drop:
                                continue
                            trial.remove(drop)
                            trial.add(arc)
                            ex.append((drop, arc))
                        if not admit(desired, trial, packs):
                            continue
                    for c in raw:
                        insert(c)
                    choices = []
                    for seq in clock(x, g, ok, raw, prior):
                        if (
                            not valid(u, seq)
                            or not safe(x, seq, u)
                            or partial(x, seq) - partial(x, u)
                        ):
                            continue
                        if protect and fast(seq, rate) > fast(u, rate):
                            continue
                        alt = prefix + seq + suffix
                        cost = v.price(g, alt)
                        if not cost:
                            continue
                        distance = sum(
                            (
                                abs(a.s - b.s) + abs(a.e - b.e)
                                for a, b in zip(seq, raw, strict=False)
                            )
                        )
                        choices.append((distance, cost["joint"], seq))
                    if not choices:
                        continue
                    if skip:
                        busy.update(range(i, i + n))
                        break
                    shift, cost, seq = min(choices)
                    z = prefix + seq + suffix
                    busy.update(range(i, i + n))
                    live = trial
                    used.update((c[1] for _, c in ex))
                    rows.append(
                        dict(
                            w=w,
                            d=d,
                            arm=name,
                            p=p,
                            phase=phase,
                            delta=cost - joint,
                            retime=shift,
                            slots=len(ex),
                            read_ms=fast(seq, rate) - fast(u, rate),
                            added=sorted(edges(seq) - edges(u)),
                            ex=ex,
                        )
                    )
                    joint = cost
                    break
        assert len(live) == len(active) and all(admit(q, live, packs) for q in old + [struct(z)])
        assert v.price(g, z)["joint"] == joint and valid(t, z)
        cues(w, d, z)
        out[name] = z
        price.append(
            dict(
                w=w,
                d=d,
                arm=name,
                active=len(live),
                paid=len(packs),
                used=s["used"],
                swaps=len(used),
                joint_delta=joint - base["joint"],
            )
        )
    return z


def setup(w, ix):
    d = dims(w)[ix]
    x, g, s, pay, extra = paid(w, d)
    from . import cost as cost19
    from . import selection as selection20

    g.extra = set(extra)
    g.roles = x.ls[-1]
    q = [
        k
        for k in read(root(w, d) / "diagnostics" / (w + ".json"))["diag"]
        if k.get("kind") == "reserve"
        and k["round"]
        == max([1] + [i for i, o in enumerate(env45.stage(root(w, d), w), 1) if o["rebuild"]])
    ]
    from .cost_audit import available

    if q:
        assert len(q) == 1
        x.dead30 = q[0]["schedule"]
    t = tuple(Cue(*c) for c in s["winner"])
    src = selection20.price(g, t)
    assert src and src["joint"] <= next(
        u["joint"] for u in s["offers"] if u["idx"] == s["chosen"] and u["path"] == s["winner"]
    )

    def insert(c):
        k = shape(c)
        if k in g.ids:
            return
        if (c.l, c.r) not in g.top:
            raise KeyError(k)
        arc = cost19.arc(g, *k)
        g.ids[k] = len(g.arr)
        g.arr.append(arc)

    return (x, g, s, src, t, insert, available, selection20, pay)
