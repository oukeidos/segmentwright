"""Check local phonetic evidence without copying recognition output into subtitles."""

import unicodedata
from collections import defaultdict

from . import replies
from .refinement import proposals, review, solve, timing_prior


def clean(text):
    return "".join(i for i in text if i.isalnum())


def normalize(text):
    t = clean(unicodedata.normalize("NFKC", text))
    return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in t)


def checks(data, active):
    for k, x in data.items():
        text = x["text"]
        for v in x["zz"]:
            n, u = v["n"], v["u"]
            i, j, p, _, _, mark = x["y"][n]
            left, right = clean(text[i:u]), clean(text[u:j])
            if (
                not v["token"]
                or p
                or mark
                or not left
                or not right
                or max(u - i, j - u) > 16
                or min(len(left), len(right)) > 3
            ):
                continue
            edited = any(z == k and a < j and b > i for z, a, b in active)
            if not edited and not (v["diff"] and v["vote"] == 2 and not v["review"]):
                continue
            lo, hi = (max(i, u - 6), min(j, u + 6)) if j - i > 12 else (i, j)
            tokens = [r for r in x["tokens"] if r[0] < hi and r[1] > lo]
            if not tokens:
                continue
            off = x["off"]
            a = max(0, tokens[0][2] - 160) - 350 + off
            b = min(x["limit"], tokens[-1][3] + 240) + 350 + off
            mid = sum(v["time"]) // 2 + off
            spans = [
                (max(0, lhs), r)
                for shift in (0, 160, -160)
                for lhs, r in ((a, mid + shift), (mid - shift, b))
            ]
            yield k, n, u, edited, clean(text[lo:u]), clean(text[u:hi]), spans


def assess(left, right, answers, edited):
    if len(answers) != 6 or any(t is None for t in answers):
        return None
    pairs = list(zip(map(normalize, answers[::2]), map(normalize, answers[1::2]), strict=True))

    def score(lhs, r):
        lhs, r = normalize(lhs), normalize(r)
        if not lhs or not r:
            return 0
        return sum(lhs[-2:] in a and r[:2] in b for a, b in pairs)

    lhs, r = normalize(left), normalize(right)
    if not lhs or not r:
        return None
    repeated = (
        len(r) > 1
        and sum(b.startswith(lhs[-1] + r[:2]) for _, b in pairs) >= 2
        and sum(lhs[-1] in a for a, _ in pairs) >= 2
    )
    if edited:
        if repeated and len(lhs) <= 2 and sum(b.startswith(lhs + r[:2]) for _, b in pairs) >= 2:
            return "undo"
    elif not repeated and sum(a.endswith(lhs[-2:]) and b.startswith(r[:2]) for a, b in pairs) >= 2:
        if score(left, right) > max(
            score(left[:-1], left[-1:] + right), score(left + right[:1], right[1:])
        ):
            return "mark"
    return None


def confirm(data, first, plans, recognize):
    edits = defaultdict(list)
    count = 0
    jobs = list(checks(data, first["active"]))
    answers = recognize([job[-1] for job in jobs])
    for (k, n, u, edited, left, right, _spans), observations in zip(jobs, answers, strict=True):
        count += 1
        action = assess(left, right, observations, edited)
        if action == "undo" and not any(u in (r[0], r[2]) for r in first["path"][k]):
            continue
        if action:
            edits[k, n].append((u, action))
    log = []
    for (k, n), items in edits.items():
        i, j = data[k]["y"][n][:2]
        plan = plans[k]
        for u, action in items:
            subset = [r for r in plan if r[0] < j and r[1] > i]
            if action == "undo":
                if len(subset) != 2 or subset[0][0] != i or subset[1][1] != j or subset[1][0] != u:
                    continue
                repl = [i, j, 0, 0]
            else:
                if subset != [[i, j, 0, 0]] or len(items) != 1:
                    continue
                repl = [i, j, u, 1]
            pos = plan.index(subset[0])
            plan[pos : pos + len(subset)] = [repl]
            log.append([k, n, u, action])
    return count, log


def cov(x, lhs, h, a, b):
    z = [(s, t) for i, j, s, t, *_ in x["tokens"] if i >= lhs and j <= h and t > s]
    return (
        -1
        if not z
        else round(sum(max(0, min(t, b) - max(s, a)) for s, t in z) / sum(t - s for s, t in z), 4)
    )


def screen(x, t, i, j, p, s, e):
    lhs, r = normalize(t[i:p]), normalize(t[p:j])
    z = next((v for v in x["zz"] if v["u"] == p), {})
    cv = [cov(x, i, p, s, e), cov(x, p, j, s, e)]
    echo = 0
    for m in x["y"]:
        if m[0] < j or m[3] > e + 2400:
            continue
        echo = max(
            [echo]
            + [
                k
                for k in range(3, min(8, len(r + lhs)) + 1)
                if normalize(t[m[0] : m[1]]).startswith((lhs + r)[-k:])
            ]
        )
    missing = min(len(lhs), len(r)) > 0 and 0 in cv and max(cv) >= 0.75
    repeat = (
        len(r) == 1
        and echo >= 3
        and z.get("pos") in (None, "ADP", "PART", "AUX")
        and z.get("gap", 999) < 350
    )
    if missing:
        # A line can look empty solely from a token crossing the cut. Require an actual gap.
        side = (i, p) if not cv[0] else (p, j)
        inside = [(u, v) for a, b, u, v, *_ in x["tokens"] if a < side[1] and b > side[0]]
        missing = bool(inside) and (
            min(v[0] for v in inside) >= e + 400 or max(v[1] for v in inside) <= s - 400
        )
    return dict(
        offscreen=int(missing),
        echo=echo,
        tail=int(repeat),
        speaker=z.get("vote"),
        review=z.get("review"),
        score=z.get("prod"),
        left=cv[0],
        right=cv[1],
        gap=z.get("gap"),
        pos=z.get("pos"),
    )


def reassess(x, final):
    """Inspect only changed blocks bounded by common screen edges."""
    t = x["text"]
    y = x["y"]
    i = 0
    for j in sorted({v[1] for v in y} & {v[1] for v in final}):
        b, c = ([v for v in path if i <= v[0] < j] for path in (y, final))
        before = {r[1] for r in b[:-1]}
        after = {r[1] for r in c[:-1]}
        old = {r[2] for r in b if r[2]}
        new = {r[2] for r in c if r[2]}
        flags = []
        split = 0
        if before - after and after and min(abs(a - u) for a in before for u in after) == 1:
            for u in old - (after | new):
                z = next((v for v in x["zz"] if v["u"] == u), {})
                if sum(v["turn"] and min(v["match"]) >= 2 for v in z.get("raw", [])) >= 2:
                    flags.append("erased")
                    break
        for lhs, r, p, s, e, m in c:
            if m and p and p not in old:
                diag = screen(x, t, lhs, r, p, s, e)
                if diag["tail"]:
                    flags.append("echo")
                if diag["offscreen"]:
                    flags.append("away")
                    if (
                        diag["gap"] >= 2400
                        and min(len(normalize(t[lhs:p])), len(normalize(t[p:r]))) >= 2
                    ):
                        split = p
        if flags:
            replacement = [r[:3] + [r[-1]] for r in b]
            if split and max(split - i, j - split) <= 16:
                replacement = [[i, split, 0, 0], [split, j, 0, 0]]
            yield i, j, flags, replacement
        i = j


def apply_reviews(data, verified, clock, windows, memo):
    """Retry from the same K snapshot, withdrawing one conflicting review at a time."""
    base = verified["path"]
    pending = [(k, *item) for k, x in data.items() for item in reassess(x, base[k])]
    rejected = []

    def position(k, i):
        return data[k]["origin"] + next(
            n for n, row in enumerate(data[k]["y"]) if row[0] <= i < row[1]
        )

    while pending:
        plans = _forms(base)
        for k, i, j, _, replacement in pending:
            plans[k] = (
                [r for r in plans[k] if r[1] <= i]
                + replacement
                + [r for r in plans[k] if r[0] >= j]
            )
        trial = solve(data, plans, clock, windows, memo)
        # The lower solver can withdraw a K edit to make room for a new split.
        # Do not silently sacrifice that previously accepted edit.
        if trial["rollback"]:
            (key, start, _), reason = trial["rollback"][0]
            cause = "duration" if reason == "duration" else "layout"
        else:
            damage = next(review(data, base, trial["path"]), None)
            if damage is None:
                return trial, [list(v[:4]) for v in pending], rejected
            key, start = damage[:2]
            cause = "coverage"
        anchor = position(key, start)
        nearest = min(
            range(len(pending)),
            key=lambda n: abs(position(*pending[n][:2]) - anchor),
        )
        rejected.append([*pending.pop(nearest)[:4], cause])
    return verified, [], rejected


def _forms(path):
    return {k: [r[:3] + [r[-1]] for r in rows] for k, rows in path.items()}


def _split_reply(data, current, site, clock, windows, memo):
    k, i, turn, j, onset, gap = site
    base = current["path"]
    plans = _forms(base)
    original = plans[k]
    n = original.index([i, j, turn, 1])
    split = [[i, turn, 0, 0], [turn, j, 0, 0]]
    plans[k] = original[:n] + split + original[n + 1 :]
    trial = solve(data, plans, clock, windows, memo)
    if trial["rollback"]:
        return current, "rollback"
    trial, _, _ = apply_reviews(data, trial, clock, windows, memo)
    path = trial["path"]
    if _forms(path) != plans:
        return current, "review"
    if next(review(data, base, path), None) is not None:
        return current, "coverage"

    # Layout equality above guarantees a one-to-one match outside the exchange.
    motion = 0
    for key, rows in base.items():
        other = path[key]
        if rows == other:
            continue
        if key == k:
            rows = rows[:n] + rows[n + 1 :]
            other = other[:n] + other[n + 2 :]
        for left, right in zip(rows, other, strict=True):
            motion += abs(left[3] - right[3]) + abs(left[4] - right[4])

    x = data[k]
    before = timing_prior(k, x, original, clock, memo)
    after = timing_prior(k, x, plans[k], clock, memo)
    reason = replies.decision(
        replies.exposure(x, base[k], before, n, 1, onset, gap),
        replies.exposure(x, path[k], after, n, 2, onset, gap),
        motion,
    )
    return (trial if reason == "split" else current), reason


def process(data, clock, windows, recognize, *, progress=None):
    """Single production path. Memoize only within one source and fixed signal set."""
    memo = {}
    if progress:
        progress("joint")
    plans = proposals(data)
    first = solve(data, plans, clock, windows, memo)
    count, actions = confirm(data, first, plans, recognize)
    if progress:
        progress("review")
    verified = solve(data, plans, clock, windows, memo) if actions else first
    reviewed, changes, rejected = apply_reviews(data, verified, clock, windows, memo)
    final = reviewed
    exchanges = []
    # The candidate source is the fixed reviewed path, independent of trial results.
    sites = list(replies.candidates(data, reviewed["path"]))
    if progress:
        progress("replies", 0, len(sites))
    for site in sites:
        final, reason = _split_reply(data, final, site, clock, windows, memo)
        exchanges.append([*site[:4], reason])
        if progress:
            progress("replies", len(exchanges), len(sites))
    return dict(
        first=first,
        verified=verified,
        reviewed=reviewed,
        exchanges=exchanges,
        final=final,
        checks=count,
        actions=actions,
        changes=changes,
        rejected=rejected,
    )


def assemble(pred, text, rows, draft, score):
    """Rebuild all public views from one timeline. Keep the model vote separate."""
    from .decoder import cue

    old = {(c["i"], c["j"], c["p"]): c for c in pred["cues"]}
    changed = [r[:5] for r in rows if r[2] and tuple(r[:3]) not in old]
    if changed:
        old.update(zip((tuple(r[:3]) for r in changed), score(changed), strict=True))
    cues = []
    for i, j, p, start, end, mark in rows:
        c = old.get((i, j, p), cue(text, i, j, p, start, end)).copy()
        if mark and not p:
            raise ValueError("Cannot display speaker marks without a line break")
        c.update(start_ms=start, end_ms=end, display_marker=bool(mark))
        cues.append(c)
    return dict(
        pred,
        cuts=[r[1] for r in rows[:-1]],
        lines=[r[2] for r in rows if r[2]],
        clock=[r[:5] for r in rows],
        cues=cues,
        F4=draft,
    )
