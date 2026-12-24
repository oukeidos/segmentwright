from collections import defaultdict
from copy import copy

from . import pauses as n33
from . import returns as n32
from .unicode import identity


def edge_start(view, o):
    link = n33._links(view, o)
    if not o["left"] or 0 not in link:
        return
    i = link[0]
    p = view.at(i)
    if p is None or view.after(p) != i:
        return
    end = i
    k = 0
    while k + 1 in link and view.adjacent(end, link[k + 1]):
        end = link[k + 1]
        k += 1
    if view.at(end + 1) is None and end != view.starts[-1]:
        return
    m = n33._projection(o["text"], o["norm"])[k][1]
    if identity(view.t[i : view.ends[view.pos(end)]]) == identity(o["text"][:m]):
        return p


def recovery(x, obs):
    view = copy(x)
    view.same20 = set()
    ev = n32.Evidence(view)
    v = ev.view
    confirmed = [o for o in x.obs.values() if o["indices"] and (not o["ambiguous"])]
    secondary = [o for o in confirmed if o["src"] == "cohere"]
    links = {o["id"]: set(n33._links(v, o).values()) for o in confirmed}
    proposals = defaultdict(list)
    for left_index, r, *_ in ev.pairs():
        if (
            left_index["b"] >= r["a"]
            or left_index["ambiguous"]
            or r["ambiguous"]
            or (not left_index["indices"])
            or (not r["indices"])
        ):
            continue
        i = v.at(max(left_index["indices"]) + 1)
        if (
            i is None
            or i in x.turns
            or min(r["indices"]) < i
            or (not links[left_index["id"]])
            or (not links[r["id"]])
        ):
            continue
        prev = v.before(i)
        if (
            prev not in links[left_index["id"]]
            or not left_index["a"] < x.T[prev][1] <= left_index["b"]
        ):
            continue
        left = [
            o
            for o in secondary
            if max(o["indices"]) == prev
            and prev in links[o["id"]]
            and n32.simultaneous(left_index, o)
        ]
        if not left:
            continue
        for o in secondary:
            if not n32.simultaneous(r, o) or min(o["indices"]) < i:
                continue
            shared = links[o["id"]] & links[r["id"]]
            if not shared:
                continue
            ref = min(shared)
            gaps = []
            for u in v.span(i, ref + 1):
                p = v.at(u)
                if p is None or p <= i or v.after(p) != u:
                    continue
                a, b = x.bounds(p)
                if a is None or b is None or b - a < 600 or (not x.voice[u]):
                    continue
                if not a < r["a"] < b < r["b"] or not a < o["a"] < b < o["b"]:
                    continue
                if any(i <= z <= p for z in x.turns) or not any(
                    (c <= max(o["a"], r["a"]) < b <= d for c, d in obs.vad)
                ):
                    continue
                if not any(
                    n32.simultaneous(r, o)
                    and any(
                        (max(c, o["a"], r["a"]) < min(d, o["b"], r["b"]) for c, d in x.voice[q])
                    )
                    for q in shared
                ):
                    continue
                gaps.append((p, u, a, b))
            if len(gaps) != 1:
                continue
            p, u, a, b = gaps[0]
            heads = set(v.span(i, p))
            if any(x.Z[z]["q"] > 0 or x.Z[z]["g"] >= 600 for z in range(i + 1, p)):
                continue
            if not heads or any(
                q["a"] < a and q["b"] > x.T[min(heads)][0] and heads & set(q["indices"])
                for q in confirmed
            ):
                continue
            matches = heads <= links[o["id"]] and edge_start(v, o) == i
            missed = all(not heads & set(q["indices"]) for q in confirmed) and all(
                min(z["indices"]) == u and z["matches"] and (z["matches"][0][0] > 0) for z in (r, o)
            )
            if not matches and (not missed):
                continue
            proposals[i, p].append(
                dict(
                    head=i,
                    gap=p,
                    follow=u,
                    heads=sorted(heads),
                    basis="literal" if matches else "prefix",
                    proof=[left_index["id"], r["id"], left[0]["id"], o["id"]],
                    onset=max(o["a"], r["a"]),
                    before=x.T[min(heads)],
                    next=x.T[u],
                )
            )
    for key, rows in sorted(proposals.items()):
        if any(
            other != key and max(key[0], other[0]) <= min(key[1], other[1]) for other in proposals
        ):
            continue
        yield max(rows, key=lambda e: (e["basis"] == "literal", e["onset"]))


def install_audio(boot, sound, diag):
    from . import alignment_index as obs22
    from .offset import _project

    build, project = (obs22.build, sound.project)
    static = []

    def index(x):
        obs = build(x)
        static.append((obs, list(recovery(x, obs))))
        return obs

    def revise(x, k, ac, decision, arm):
        project(x, k, ac, decision, arm)
        obs, candidates = static[0]
        rows = []
        changed = set()
        for e in candidates:
            i, p, u = (e["head"], e["gap"], e["follow"])
            if any(i <= z <= p for z in x.turns | x.split21 | x.same20):
                continue
            if any(i < z["end"] < p for z in x.ac[k]["timeline"]["spans"]):
                continue
            paid = x.T[min(e["heads"])] != e["before"] or x.T[u] != e["next"]
            if paid and (not e["onset"] <= x.T[min(e["heads"])][0] < x.T[u][0]):
                continue
            if not paid:
                if not x.voice[u]:
                    continue
                start, end = (x.voice[u][0][0], x.voice[u][-1][1])
                for q in e["heads"]:
                    x.voice[q] = []
                    x.defend[q] = (start, end)
                    x.clash.discard(q)
                for q in range(i, p + 1):
                    left_index = start if q > i else x.T[x.left[i]][1]
                    x.Z[q] = dict(
                        x.Z[q],
                        l=left_index,
                        r=start,
                        g=start - left_index,
                        q=obs.activity(left_index, start)["quiet"],
                        J=0,
                    )
                    changed.add(q)
            rows.append(e)
            diag.append(dict(kind="anchored-prefix", stage=k + 1, paid=paid, **e))
        if changed:
            d = dict(
                text=x.text,
                scores={
                    str(p): dict(
                        available=True, usable=v["available"], inside=v["inside"], L=v["L"]
                    )
                    for p, v in x.scores.items()
                },
            )
            z = copy(x)
            prev = boot.g.read
            try:
                boot.g.read = lambda _: d
                boot.g.prepare(z, x.options)
            finally:
                boot.g.read = prev
            for p in changed:
                x.term[p] = z.term[p]
                x.hard.discard(p)
                x.conflict.pop(p, None)
                if p in z.hard:
                    x.hard.add(p)
                if p in z.conflict:
                    x.conflict[p] = z.conflict[p]
        if rows:
            _project(x, k, rows, True, sound)

    obs22.build = index
    sound.project = revise
