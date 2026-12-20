"""Separate turn evidence, speaker identity and display decisions."""

import re
import unicodedata
from collections import defaultdict

REPLY = set(
    "うん はい え ええ あ あっ ああ えっ へえ いや お おう そう まあ ちょっと もしもし "
    "ありがとう ごめん なるほど はあ よいしょ ううん あの".split()
)
ENDING = re.compile(
    r"へん|ひん|ねん|やん|です|ます|ません|ました|でした|ない|った|たい|てる|てた|ください|ございます|"
    r"ございま|ちゃう|じゃん|けど|ので|って|から|だけ|っす"
)
FRAGILE = set("っゃゅょぁぃぅぇぉーッャュョァィゥェォンん")


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def match(a, b, tail=False):
    """Require the boundary itself to match. Never use matching indices for slicing."""
    a, b = norm(a), norm(b)
    if tail:
        a, b = a[::-1], b[::-1]
    return next(
        (n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def classify(z):
    u, left, right = z["u"], z["left"], z["right"]
    raw = z["raw"]
    edges = z["edges"]
    good = [m for m in edges if not m["bad"]]
    lhs = [m for m in good if m["j"] == u and m["turn"][1]]
    r = [m for m in good if m["i"] == u and m["turn"][0]]
    conflict = any(m["turn"][int(m["j"] == u)] is False for m in good)
    dual = bool(lhs and r)
    mt = bool(lhs or r)
    overlap = dual and min(m["b"] for m in lhs) > max(m["a"] for m in r) + 120
    changed = [m for m in raw if m["turn"]]
    repeat = len({m["win"] for m in changed if min(m["match"]) >= 2}) >= 2
    mixed = any(not m["turn"] for m in raw)

    modern = z["modern"]
    vote = z["vote"]
    diff = z["diff"]
    gap = z["gap"]
    response = right in REPLY or left in REPLY
    z.update(
        dual=dual,
        mt=mt,
        mixed=mixed,
        overlap=overlap,
        reason="insufficient",
        turn="uncertain",
        line=False,
        mark=False,
        move="",
        action="keep",
    )

    def reject(reason):
        z["reason"] = reason

    def accept(reason, mark, move=""):
        z.update(
            reason=reason,
            turn="supported" if mark else "possible",
            line=True,
            mark=bool(mark),
            move=move,
        )

    if not z["token"] or not norm(left) or not right[0].isalnum() or right[0] in FRAGILE:
        return reject("protected_token")
    if right.startswith(
        ("へん", "ひん", "ねん", "ございます", "ました", "ません", "じゃん", "けど", "ので", "って")
    ):
        return reject("protected_ending")
    if (z["pos"] in ("ADP", "PART", "AUX", "SCONJ") or ENDING.match(right)) and not (
        (diff and vote == 2 and (repeat or dual or gap >= 450))
        or right in REPLY
        or (changed and right in ("は?", "は？") and gap >= 700)
        or (left in REPLY and right.startswith("だから") and gap >= 400 and changed)
    ):
        return reject("particle_or_auxiliary")
    if overlap:
        return reject("overlap")
    if len({x["win"] for x in z["aba"]}) >= 2 and z["duration"] >= 350:
        return accept("anchored_return", True, "return")
    if dual and z["across"] and changed and gap >= 500 and right in REPLY and modern > 0.90:
        return accept("competing_continuation", False)
    if (
        not z["across"]
        and left in REPLY
        and gap >= 350
        and any(m["text"][0].endswith(("?", "？")) and m["match"][1] >= 4 for m in changed)
    ):
        return accept("short_question", not mixed and not conflict)
    if conflict or z["across"]:
        return reject("conflicting_map")

    # A matched two-part short chunk is usable even when surrounding context is sparse.
    weak = [m for m in edges if m["bad"] == ["context"] and abs(m["delta"]) <= 250]
    if (
        gap >= 450
        and min(len(left), len(right)) >= 2
        and any(
            a["j"] == u == b["i"]
            and a["win"] == b["win"]
            and a["turn"][1]
            and b["turn"][0]
            and 200 <= b["a"] - a["b"] <= 1500
            for a in weak
            for b in weak
        )
    ):
        return accept("short_context_pair", vote == 2 or diff)
    if (
        lhs
        and z["pos"] == "INTJ"
        and any(
            m["i"] == u
            and m["turn"][0]
            and m["bad"] == ["partial"]
            and abs(m["delta"]) <= 200
            and match(right, m["heard"], True) >= 7
            for m in edges
        )
    ):
        return accept("response_with_matching_tail", True)
    if (
        right in ("は?", "は？")
        and gap >= 700
        and any(
            m["match"][0] >= 4 and norm(m["text"][1]) == "は" and m["text"][1].endswith(("?", "？"))
            for m in changed
        )
    ):
        return accept("standalone_question", True)
    if (
        left in REPLY
        and right.startswith(("はい", "ええ", "うん"))
        and gap >= 600
        and any(
            m["i"] == u
            and m["turn"][0]
            and m["bad"] == ["coverage"]
            and match(right, m["heard"]) >= 2
            and abs(m["delta"]) <= 350
            for m in edges
        )
    ):
        return accept("reply_after_interjection", False)
    if repeat and diff and mt and not mixed and (dual or z["left_ms"] >= 450):
        return accept("repeated_local_turn", True)
    if dual and repeat and not mixed and min(len(left), len(right)) >= 2:
        return accept("repeated_pair", diff or modern > 0.2 or z["nemo"] > 0.25)
    if (
        lhs
        and vote == 2
        and right in REPLY
        and any(
            m["i"] == u and norm(m["heard"]) == right and m["turn"][0] and abs(m["delta"]) <= 200
            for m in edges
        )
    ):
        return accept("matched_answer", True)
    if dual and (diff or modern >= 0.8):
        return accept("matched_pair", True)
    if mt and vote == 2 and (diff or changed or right.endswith(("?", "？"))):
        return accept("edge_plus_speaker", True)
    if mt and diff and any(m["i"] < u - len(left) or m["j"] > u + len(right) for m in lhs + r):
        return accept("cross_cue_phrase", True)
    if mt and response and modern >= 0.85 and gap >= 600 and len(left) >= 2:
        if right in REPLY and len(left) <= 6 and any(m["i"] > u - len(left) for m in lhs):
            return reject("partial_left_context")
        return accept("response_pause", diff or (vote == 2 and not mixed))


def plain(i, j, q):
    if j - i <= 16:
        return [i, j, 0, 0]
    if i < q < j and max(j - q, q - i) <= 16:
        return [i, j, q, 0]
    return None


def proposal(layout, group):
    n = group[0]["n"]
    i, j, q, _, _, mark = layout[n]
    selected = sorted((z for z in group if z["line"]), key=lambda z: z["u"])
    if mark or not selected:
        return
    a = selected[0]
    u = a["u"]

    prev = layout[n - 1] if n else None
    nxt = layout[n + 1] if n + 1 < len(layout) else None
    to_prev = any(not x["bad"] and x["j"] == u and x["i"] < i for x in a["edges"])
    to_next = any(not x["bad"] and x["i"] == u and x["j"] > j for x in a["edges"])
    if len(selected) == 2:
        b = selected[1]
        v = b["u"]
        middle = any(
            m["i"] == u and m["j"] == v and all(m["turn"]) and not m["bad"] for m in a["edges"]
        )
        if v - u <= 16 and j - v <= 16 and (a["mark"] or middle) and b["mark"]:
            tail = [u, j, v, 1]
            if to_prev and prev and not prev[-1] and u - i <= 6:
                first = plain(prev[0], u, prev[2] or i)
                if first:
                    return n - 1, n + 1, [first, tail], "prev+mark", selected
            if u - i <= 16 and a["left_ms"] + a["gap"] >= 850:
                return n, n + 1, [[i, u, 0, 0], tail], "split+mark", selected
        return
    if len(selected) != 1:
        return
    # A second well-supported change cannot silently disappear during reflow.
    if any(
        z is not a
        and z["mt"]
        and z["diff"]
        and z["token"]
        and len({m["win"] for m in z["raw"] if m["turn"] and min(m["match"]) >= 2}) >= 2
        for z in group
    ):
        return
    if a["move"] == "return" and nxt and not nxt[-1] and not nxt[2] and j - u <= 4:
        first = plain(i, u, q)
        if first:
            return n, n + 2, [first, [u, nxt[1], j, 1]], "next+mark", selected
    if a["mark"] and to_next and nxt and not nxt[-1] and j - u <= 6 and a["dual"]:
        first, second = plain(i, u, q), plain(u, nxt[1], nxt[2] or j)
        if first and second:
            return n, n + 2, [first, second], "next", selected
    if a["mark"] and to_prev and prev and not prev[-1] and u - i <= 6:
        first, second = plain(prev[0], u, prev[2] or i), plain(u, j, q)
        if first and second:
            return n - 1, n + 1, [first, second], "prev", selected
    if max(u - i, j - u) <= 16:
        if not a["mark"] and q and a["reason"] != "reply_after_interjection":
            return
        return n, n + 1, [[i, j, u, int(a["mark"])]], "mark" if a["mark"] else "wrap", selected
    if a["mark"] and a["left_ms"] + a["gap"] >= 850 and a["duration"] >= 850:
        first, second = plain(i, u, q), plain(u, j, q)
        if first and second:
            return n, n + 1, [first, second], "split", selected


def decide(layout, zz):
    base = [[i, j, q, m] for i, j, q, _, _, m in layout]
    groups = defaultdict(list)
    for z in zz:
        classify(z)
        groups[z["n"]].append(z)
    patches = {}
    busy = set()
    for n, group in groups.items():
        plan = proposal(layout, group)
        if plan:
            lo, hi, parts, action, chosen = plan
            if busy.isdisjoint(range(lo, hi)) and not any(
                k != n and any(z["line"] for z in groups.get(k, ())) for k in range(lo, hi)
            ):
                patches[lo] = parts
                busy.update(range(lo, hi))
                for z in chosen:
                    z["action"] = action
        for z in group:
            if layout[n][-1]:
                z["action"] = "existing_mark"
            elif z["line"] and z["action"] == "keep":
                z["action"] = "abstain_layout"
    out = [r for n, row in enumerate(base) for r in patches.get(n, [] if n in busy else [row])]
    assert out[0][0] == 0 and out[-1][1] == base[-1][1]
    assert all(a[1] == b[0] for a, b in zip(out, out[1:], strict=False))
    assert all(
        i < j and (i < q < j and max(q - i, j - q) <= 16 if q else j - i <= 16 and not m)
        for i, j, q, m in out
    )
    assert all(row in out for row in base if row[-1])
    return out
