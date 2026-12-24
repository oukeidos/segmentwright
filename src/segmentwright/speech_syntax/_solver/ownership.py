import math
from copy import deepcopy

from .normalize import norm


def match(x, y):
    return max((n for n in range(1, min(len(x), len(y), 8) + 1) if x[-n:] == y[-n:]), default=0)


def flanks(c, job, left_index, r):
    return (
        match(c.span(max(0, left_index - 16), left_index), norm(job["texts"][2])),
        match(c.span(r, r + 16)[::-1], norm(job["texts"][3])[::-1]),
    )


def possible(c, i):
    return (
        i in c.Z
        and i not in c.denied
        and (c.Z[i]["l"] is not None)
        and (c.t[i] not in "。？！?!、，,．）)]】」』》〉〕…")
        and (c.t[i - 1] not in "（([【「『《〈〔")
    )


def ranges(c, ends):
    for left_index, r in zip([0] + ends, ends, strict=False):
        if not c.span(left_index, r):
            return False
    return True


def proposals(c, jobs):
    log = []
    for job in jobs:
        if not job.get("texts"):
            continue
        refs = job["references"]
        pairs = sorted({tuple(p) for x in refs for p in x.get("pairs", [])})
        if not pairs:
            continue
        c0, c1 = map(norm, job["texts"][:2])
        eligible = []
        for left_index, r in pairs:
            if not all(possible(c, p) for p in (left_index, r)):
                continue
            text = c.span(left_index, r)
            left, right = flanks(c, job, left_index, r)
            windows = sum([left_index, r] in x.get("pairs", []) for x in refs)
            a, b = (c.Z[left_index]["r"], c.Z[r]["l"])
            core = c0 == text
            padded = text in c1
            ok = job["a"] - 220 <= a < b <= job["b"] + 220 and b - a <= 2600
            supported = bool(
                core
                and (padded or min(left, right) >= 2 or windows >= 2)
                or (text == c1 and min(left, right) >= 2 and (windows >= 2) and (not c0))
            )
            strong = bool((left >= 2 or right >= 2 or windows >= 2) and supported)
            row = dict(
                op="middle",
                at=[left_index, r],
                left=left,
                right=right,
                windows=windows,
                core=core,
                padded=padded,
                acoustic=[job["a"], job["b"]],
                aligned=[a, b],
                ids=[x["origin"] for x in refs if [left_index, r] in x.get("pairs", [])],
                state="candidate" if ok and strong else "insufficient",
            )
            log.append(row)
            if row["state"] == "candidate":
                eligible.append(((core, text == c1, min(left, right), windows, left + right), row))
        eligible.sort(key=lambda v: v[0], reverse=True)
        for j, (key, row) in enumerate(eligible):
            if j or (len(eligible) > 1 and key == eligible[1][0]):
                row["state"] = "ambiguous"
    return log


def pause_candidates(c, i, job):
    z = c.Z[i]
    opts = []
    if not job or not job.get("texts") or c.L(i) > -0.85:
        return opts
    a, b = (z["l"], z["r"])
    oldL, oldR = flanks(c, job, i, i)
    for p in range(max(1, i - 3), min(len(c.t), i + 4)):
        if p == i or not possible(c, p):
            continue
        s = c.span(min(i, p), max(i, p))
        if not 1 <= len(s) <= 2:
            continue
        distance = a - c.Z[p]["l"] if p < i else c.Z[p]["r"] - b
        if not 0 <= distance <= 450:
            continue
        left, right = flanks(c, job, p, p)
        punct = c.t[p - 1] in "。！？!?"
        inside = bool(c.lm[p]["inside"])
        gain = c.L(p) - c.L(i)
        support = left >= 2 and left > oldL if p > i else right >= 2 and right > oldR
        against = oldL >= 3 and oldL > left if p < i else oldR >= 3 and oldR > right
        anchored = any(
            p in x.get("both", []) and abs(x["a"] - a) <= 240 and (abs(x["b"] - b) <= 240)
            for x in c.moss
        )
        token = bool(c.lm[i]["inside"]) and (not inside)
        allow = (
            not against
            and (not inside)
            and (gain >= 0.65)
            and (
                punct
                and c.t[i - 1] not in "。！？!?"
                or anchored
                or support
                or (token and gain >= 1.55 and (c.L(p) >= 0.6) and (len(s) == 1))
            )
        )
        score = gain + 0.5 * punct + 0.45 * support + 0.45 * anchored + 0.25 * token - 0.15 * len(s)
        opts.append(
            dict(
                to=p,
                shift_ms=distance,
                language_gain=round(gain, 4),
                left=left,
                right=right,
                punctuation=punct,
                token=token,
                support=support,
                against=against,
                moss=anchored,
                accept=allow,
                score=round(score, 5),
            )
        )
    return sorted(opts, key=lambda x: (-x["score"], x["to"]))


def update(c, enabled=True):
    subjects = dict(pcm=c.pcm, jobs=c.probes)
    assert subjects["pcm"] == c.pcm
    jobs = subjects["jobs"] if enabled else []
    c.moss = [x for x in c.raw if x["src"] == "moss"]
    own = deepcopy(c.o["events"])
    chosen = {e["selected"]: e for e in own if e["selected"]}
    assert len(chosen) == len(c.o["ends"]) - 1
    changes = proposals(c, jobs)
    locks = {}
    protected = set()

    def move(i, p):
        v = c.Z[i]
        e = chosen.pop(i)
        e.update(
            selected=p, original=i, kind="pause", attention=False, review_at=None, pending=None
        )
        chosen[p] = e
        locks[p] = (v["l"], v["r"])

    for row in changes:
        if row["state"] != "candidate":
            continue
        left_index, r = row["at"]
        if any(left_index < i < r for i in chosen):
            row["state"] = "internal_boundary"
            continue
        trial = set(chosen)
        moves = []
        conflict = False
        for p, edge in [(left_index, 0), (r, 1)]:
            if p in chosen:
                continue
            i = (
                max((i for i in chosen if i < left_index), default=0)
                if not edge
                else min((i for i in chosen if i > r), default=len(c.t))
            )
            if i in chosen and len(c.span(min(i, p), max(i, p))) <= 2:
                z = c.Z[i]
                delta = (
                    abs(row["acoustic"][edge] - z["lr"[edge]]) if z["l"] is not None else math.inf
                )
                if (
                    delta <= 410
                    and chosen[i]["kind"] == "pause"
                    and (i not in protected)
                    and (c.L(i) < -0.85)
                    and (c.L(p) - c.L(i) > 0.65)
                    and (row["left" if not edge else "right"] >= 2)
                ):
                    moves.append((i, p))
                    trial.remove(i)
                elif delta <= 410:
                    conflict = True
            trial.add(p)
        if conflict or not ranges(c, sorted(trial) + [len(c.t)]):
            row["state"] = "neighbor_conflict"
            continue
        for i, p in moves:
            move(i, p)
        extra = []
        for p in [left_index, r]:
            if p in chosen:
                continue
            e = dict(
                kind="review",
                selected=p,
                top=p,
                ids=row["ids"],
                pending=None,
                attention=False,
                review_at=None,
                unresolved_turn=False,
                mid_response=True,
            )
            own.append(e)
            chosen[p] = e
            extra.append(p)
        protected.update((left_index, r))
        row.update(
            state="applied" if moves or extra else "already_separate", moves=moves, added=extra
        )
    jobs_by_point = {
        r["point"]: job for job in jobs for r in job["references"] if r["op"] == "pause"
    }
    for i in sorted(jobs_by_point):
        if i not in chosen or i in protected or chosen[i]["kind"] != "pause":
            continue
        opts = pause_candidates(c, i, jobs_by_point[i])
        best = [x for x in opts if x["accept"]]
        row = dict(op="pause", old=i, options=opts, state="keep")
        changes.append(row)
        if not best or (len(best) > 1 and best[0]["score"] - best[1]["score"] < 0.25):
            continue
        p = best[0]["to"]
        if any(min(i, p) <= j <= max(i, p) for j in chosen if i != j):
            continue
        trial = sorted(set(chosen) - {i} | {p}) + [len(c.t)]
        if not ranges(c, trial):
            continue
        idx = trial.index(p)
        left = trial[idx - 1] if idx else 0
        right = trial[idx + 1]
        if min(len(c.span(left, p)), len(c.span(p, right))) < 2:
            continue
        move(i, p)
        row.update(state="applied", new=p)
    ends = sorted(chosen) + [len(c.t)]
    assert ends == sorted(set(ends)) and all(
        e["selected"] in ends for e in c.o["events"] if e["kind"] == "turn" and e["selected"]
    )
    return (own, ends, locks, changes)


def review(c, events, plans):
    borders = {p for x in plans for p in x["ends"][:-1]} | {x["b"] for x in plans[:-1]}
    changes = []
    assigned = {e["selected"] for e in events if e["selected"] and e["kind"] == "turn"}
    obs = {x["id"]: x for x in c.raw}
    for e in events:
        if e["kind"] not in ["hold", "review", "pause"] or not e.get("M") or e.get("C"):
            continue
        group = [obs[i] for i in e["ids"]]
        eligible = []
        for p in sorted(borders.intersection(map(int, e["points"]))):
            q = e["points"][str(p)]
            if p in assigned or not possible(c, p) or (e["selected"] and e["selected"] != p):
                continue
            direct = [
                x
                for x in group
                if x.get("M") and (not x.get("detached")) and (p in x["left"] + x["right"])
            ]
            if not direct or q["C"] or q["d"] > 380:
                continue
            overlap = any(x["over"] and x["a"] >= x["b"] - 120 for x in direct)
            support = bool(e["D"] or q["K"] >= 2 or (overlap and e["J"] >= 1))
            trusted = bool(q["B"] or q["R"] or q["K"] >= 1 or (c.L(p) >= 0.85))
            if not support or not trusted or c.L(p) < -0.45:
                continue
            eligible.append(p)
        if len(eligible) != 1:
            continue
        p = eligible[0]
        if any(abs(i - p) <= 2 for i in assigned):
            continue
        changes.append(dict(op="turn", ids=e["ids"], old=e["pending"], position=p, was=e["kind"]))
        e.update(
            kind="turn", selected=p, pending=None, attention=False, review_at=None, final_line=True
        )
        assigned.add(p)
    return changes
