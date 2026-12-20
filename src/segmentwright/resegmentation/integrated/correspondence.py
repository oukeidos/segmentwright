"""Project MOSS speech onto source characters with a text-only semi-global lattice."""

import unicodedata as ud
from collections import defaultdict
from functools import lru_cache

from .features import tagger


def _is_cjk(char):
    return "CJK" in ud.name(char, "")


def norm(s):
    end = 0
    for i in range(len(s)):
        if i < end:
            continue
        end = i + 1
        while end < len(s) and s[end] in "\u3099\u309aﾞﾟ":
            end += 1
        c = s[i:end]
        for u in ud.normalize("NFKC", c).casefold():
            if ud.category(u)[0] in "LN":
                yield chr(ord(u) - 96) if "ァ" <= u <= "ヶ" else u, i, end


@lru_cache(4096)
def normalize(s, reading):
    chars = list(norm(s))
    base = "".join(c for c, _, _ in chars)
    plain = chars
    if not reading or not base:
        return plain
    out = []
    k = 0
    for token in tagger()(base):
        word = token.surface
        end = k + len(word)
        if not word or base[k:end] != word:
            return plain
        # Expand only known tokens containing kanji. Keep per-character
        # source spans for kana-only tokens, numbers and unknown words.
        kana = token.feature.kana if not token.is_unk and any(map(_is_cjk, word)) else None
        reading_chars = "".join(u for u, _, _ in norm(kana)) if kana else ""
        if not reading_chars or reading_chars == word:
            out.extend(plain[k:end])
        else:
            out.extend((u, chars[k][1], chars[end - 1][2]) for u in reading_chars)
        k = end
    return out if k == len(chars) else plain


def distance(x, y):
    # Free unaligned prefix and suffix of chunk text x. Entire output y is charged.
    v = [list(range(len(y) + 1))]
    for a in x:
        old = v[-1]
        cur = [0]
        for j, b in enumerate(y):
            cur.append(min(old[j + 1] + 1, cur[j] + 1, old[j] + (a != b)))
        v.append(cur)
    return v


def lattice(x, y):
    n, m = len(x), len(y)
    f = distance(x, y)
    r = distance(x[::-1], y[::-1])
    cost = r[n][m] if n == 0 else min(row[m] for row in f)
    opts = []
    gaps = []
    possible = set()
    for i, c in enumerate(x):
        row = f[i]
        tail = r[n - i - 1]
        cand = [j for j, b in enumerate(y) if b == c and row[j] + tail[m - j - 1] == cost]
        opts.append(cand)
        possible.update(cand)
        gaps.append(
            any(
                row[j] + tail[m - j] + 1 == cost
                or (j < m and c != y[j] and row[j] + 1 + tail[m - j - 1] == cost)
                for j in range(m + 1)
            )
            or r[n - i - 1][m] == cost
            or f[i][m] == cost
        )
    # Reference characters outside the alignment may also be free on some path.
    left = max(i for i in range(n + 1) if r[n - i][m] == cost)
    right = min(i for i in range(n + 1) if f[i][m] == cost)
    for i in range(n):
        gaps[i] |= i < left or i >= right
    return cost, opts, gaps, sorted(set(range(m)) - possible)


def align(text, segments, reading):
    ref = normalize(text, reading)
    out = [(c, k, lhs, h) for k, s in enumerate(segments) for c, lhs, h in normalize(s, reading)]
    x = "".join(t[0] for t in ref)
    y = "".join(t[0] for t in out)
    cost, opts, gaps, extra = lattice(x, y)
    return dict(ref=ref, out=out, cost=cost, options=opts, gaps=gaps, extra=extra)


def diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _project(x, ss, rd):
    z = align(x, ss, rd)
    a = z["ref"]
    b = z["out"]
    out = []
    mapping = defaultdict(list)
    for (_, lhs, h), opts, gap in zip(a, z["options"], z["gaps"], strict=False):
        if opts and not gap and len(set(b[p][1] for p in opts)) == 1:
            mapping[b[opts[0]][1]].append((lhs, h, opts))
    total = sum(map(len, mapping.values()))
    for j in range(len(ss)):
        m = mapping[j]
        ids = [i for i, u in enumerate(b) if u[1] == j]
        if not m:
            out.append(None)
            continue
        lhs = m[0][0]
        h = m[-1][1]
        ok = m[0][2] == [ids[0]] and m[-1][2] == [ids[-1]]
        coverage = len(m) / max(len(ids), sum(p < h and q > lhs for _, p, q in a))
        out.append(dict(lhs=lhs, h=h, edge=ok, cov=round(coverage, 6), ctx=total, rd=rd))
    return out


@lru_cache(1024)
def _readings(word):
    # UniDic N-best contains multiple analyses separated by EOS. Only
    # consider a reading for the entire short word, never a substring.
    choices = set()
    for row in tagger().nbest(word, 4).splitlines():
        fields = row.split("\t")
        if len(fields) >= 2 and fields[0] == word:
            kana = "".join(c for c, _, _ in norm(fields[1]))
            if len(kana) >= 2:
                choices.add(kana)
    return tuple(sorted(choices))


def project(x, ss, rd):
    result = _project(x, ss, rd)
    if not rd:
        return result
    source = "".join(c for c, _, _ in normalize(x, False))
    for i, segment in enumerate(ss):
        if result[i] and result[i]["edge"]:
            continue
        word = "".join(c for c, _, _ in normalize(segment, False))
        if not (1 <= len(word) <= 3 and all(map(_is_cjk, word))):
            continue
        matches = [kana for kana in _readings(word) if source.count(kana) == 1]
        if len(matches) != 1:
            continue
        # Change one MOSS hypothesis only. Keep all other projections
        # and require both endpoints and full coverage on the retry.
        trial = list(ss)
        trial[i] = matches[0]
        alt = _project(x, trial, True)[i]
        if alt and alt["edge"] and alt["cov"] == 1:
            result[i] = alt
    return result


def one(w, parts):
    lo, hi = w["start_sample"] / 16, w["end_sample"] / 16
    data = []
    x = ""
    for k, f in parts:
        s, t, shift = f["text"], f["tokens"], f["off"]
        data.append((len(x), len(x) + len(s), k, shift, t))
        x += s
    seg = w["segments"]
    ss = [u["text"] for u in seg]
    maps = [project(x, ss, r) for r in [False, True]]
    for i, u in enumerate(seg):
        aa, bb = round(u["start_ms"]), round(u["end_ms"])
        opts = [m[i] for m in maps if m[i]]
        q = dict(
            win=w["id"],
            idx=i,
            heard=u["text"],
            maps=opts,
            limits=[lo, hi],
            margin=min(aa - lo, hi - bb),
            mclock=[aa, bb],
        )
        if not opts or bb <= aa:
            yield dict(q, fail="no_mapping")
            continue
        z = max(opts, key=lambda y: (y["edge"], y["cov"], not y["rd"]))
        lhs, h = z["lhs"], z["h"]
        bad = []
        if not z["edge"]:
            bad.append("partial")
        if z["cov"] < 0.75:
            bad.append("coverage")
        if z["ctx"] < 8:
            bad.append("context")
        if any(y["edge"] and (lhs, h) != (y["lhs"], y["h"]) for y in opts):
            bad.append("reading_conflict")
        if q["margin"] < 300:
            bad.append("edge")
        if any(a != i and y["start_ms"] < bb and y["end_ms"] > aa for a, y in enumerate(seg)):
            bad.append("overlap")
        q["turn"] = [
            seg[a]["channel"] != u["channel"] if 0 <= a < len(seg) else None for a in (i - 1, i + 1)
        ]
        chunk = next((v for v in data if v[0] <= lhs < h <= v[1]), None)
        if not chunk:
            yield dict(q, fail="seam")
            continue
        start, end, k, shift, t = chunk
        lhs -= start
        h -= start
        ii = [j for j, v in enumerate(t) if v[0] < h and v[1] > lhs]
        if not ii:
            yield dict(q, fail="no_token")
            continue
        a, b = ii[0], ii[-1] + 1
        if t[a][0] != lhs or t[b - 1][1] != h:
            bad.append("split_token")
        if b - a < 2:
            bad.append("short")

        def norm(s):
            return "".join(c for c, *_ in normalize(s, False))

        text = x[start:end]
        ph = text[t[a][0] : t[b - 1][1]]
        u0 = norm(text)
        u1 = norm(ph)
        if not u1 or u0.find(u1) != u0.rfind(u1):
            bad.append("repeat")
        old = [t[a][2], t[b - 1][3]]
        new = [aa - shift, bb - shift]
        gap = diff(old, new)
        length = max(y[3] - y[2] for y in t[a:b])
        yield dict(
            q,
            k=k,
            a=a,
            b=b,
            phrase=ph,
            old=old,
            new=new,
            gap=gap,
            longest=length,
            bad=bad,
            uid=f"{k}.{a}.{b}",
        )


def map_windows(data, windows):
    # Same channel number in distinct windows is not a speaker identity.
    matches = defaultdict(list)
    edges = defaultdict(list)
    for win in windows:
        if not win["segments"]:
            continue
        parts = [
            (k, x)
            for k, x in data.items()
            if x["off"] * 16 < win["end_sample"]
            and x["off"] * 16 + x["samples"] > win["start_sample"]
        ]
        if not parts:
            continue
        for r in one(win, parts):
            if "uid" not in r:
                continue
            # A weak match wholly outside its chunk must not create a
            # competing endpoint or suppress an in-chunk observation.
            if "partial" in r["bad"] or "coverage" in r["bad"]:
                start, end = r["new"]
                if end <= 0 or start * 16 >= data[r["k"]]["samples"]:
                    continue
            matches[r["uid"]].append(r)
            for j, c in enumerate("ab"):
                edges[r["k"], c, r[c]].append(r["new"][j])
    for choices in matches.values():
        best = max(choices, key=lambda r: r["margin"])
        if any(diff(r["new"], best["new"]) > 400 for r in choices):
            best["bad"].append("windows")
        for c in "ab":
            times = edges[best["k"], c, best[c]]
            if max(times) - min(times) > 400:
                best["bad"].append("conflict_" + c)
        data[best["k"]]["mapped"].append(best)
