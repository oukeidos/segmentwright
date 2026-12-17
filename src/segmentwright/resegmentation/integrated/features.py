"""Reference-free text, syntax, timing and speech features on character boundaries."""

import unicodedata
from functools import cache
from hashlib import sha256
from itertools import pairwise

import numpy as np


@cache
def tagger():
    from fugashi import Tagger

    return Tagger()


def digest(s):
    return sha256(s.encode()).hexdigest()


def stripped(s):
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PZ" and not c.isspace())


FIN = "。？！!?｡⁉"


SOFT = "、，…〜～,"


SMALL = "ーっゃゅょぁぃぅぇぉッャュョァィゥェォ"


def punct(c):
    return not stripped(c)


def language(text, syntax):
    n = len(text)
    rows = [{} for _ in range(n + 1)]
    for p in range(1, n):
        a, b = text[p - 1], text[p]
        left, right = text[:p], text[p:]
        rows[p].update(
            {
                "txt.stop": a in FIN,
                "txt.soft": a in SOFT,
                "txt.bad": punct(b) and b not in "「『",
                "txt.micro": b in SMALL,
                "txt.digit": a.isdigit() and (b.isdigit() or b in "円時分秒億万人年月日歳回つ"),
                "txt.end": left.endswith(
                    (
                        "ね",
                        "よ",
                        "わ",
                        "だ",
                        "の",
                        "けど",
                        "でしょ",
                        "はい",
                        "うん",
                        "です",
                        "ます",
                        "か",
                        "な",
                        "じゃん",
                        "た",
                        "でしょう",
                        "ない",
                        "ぞ",
                        "さ",
                    )
                ),
                "txt.reply": right.startswith(
                    (
                        "うん",
                        "はい",
                        "あの",
                        "いや",
                        "いいえ",
                        "えっ",
                        "そう",
                        "でも",
                        "じゃ",
                        "あっ",
                        "ちょっと",
                        "何",
                        "どう",
                    )
                ),
                "txt.honor": right.startswith(
                    ("さん", "ちゃん", "くん", "様", "君", "先輩", "さま")
                ),
                "txt.repeat": any(left[-k:] == right[:k] for k in range(2, min(10, p, n - p) + 1)),
            }
        )
        for k in (1, 2):
            if len(left) >= k:
                rows[p]["gram.L" + left[-k:]] = 1
            if len(right) >= k:
                rows[p]["gram.R" + right[:k]] = 1
    tokens = list(tagger()(text))
    pos = 0
    for a, b in pairwise(tokens):
        # MeCab skips ASCII whitespace. Preserve source character offsets.
        pos = text.index(a.surface, pos) + len(a.surface)
        left_pos, r = a.feature.pos1, b.feature.pos1
        rows[pos].update(
            {
                "morph.edge": 1,
                "morph.L" + left_pos: 1,
                "morph.R" + r: 1,
                "morph.pair" + left_pos + r: 1,
                "morph.final": a.feature.pos2 == "終助詞",
                "morph.connect": a.feature.pos2 == "接続助詞",
                "morph.block": left_pos == "接頭辞" or r in ("助詞", "助動詞", "接尾辞"),
                "morph.conj": bool(a.feature.cForm and "終止形" in a.feature.cForm),
            }
        )
    toks = syntax["tokens"]
    crossing = np.zeros(n + 1, dtype=int)
    for t in toks:
        lo, hi = sorted([t["head"], t["p"]])
        crossing[lo + 1 : hi + 1] += 1
    for a, b in pairwise(toks):
        p = b["p"]
        rows[p].update(
            {
                "syn.edge": 1,
                "syn.bun": b["bun"],
                "syn.sent": bool(b["sent"]),
                "syn.clause": a["clause"] != b["clause"],
                "syn.cross": min(5, int(crossing[p])),
                "syn.name": b["ent"] == "I",
                "syn.root": a["dep"] == "ROOT",
                "syn.L" + a["dep"]: 1,
                "syn.R" + b["dep"]: 1,
                "syn.linked": a["head"] == p or b["head"] == a["p"],
            }
        )
    return rows


def speaker(y, left_end, r):
    row = {}
    for w in (12, 32, 64):
        left = y[max(0, left_end - w) : left_end]
        right = y[r : r + w]
        if min(len(left), len(right)) < w // 2:
            continue
        a, b = left.mean(0), right.mean(0)
        i, j = a.argmax(), b.argmax()

        def margin(x):
            x = np.sort(x)
            return float(x[-1] - x[-2])

        conf = min(float(a[i]), float(b[j]))
        m = min(margin(a), margin(b))
        d = {
            "margin": m,
            "conf": conf,
            "shift": float(np.max(np.abs(a - b))),
            "other": float(max(np.sort(a)[-2], np.sort(b)[-2])),
            "diff": float(i != j) * conf,
            "clear": bool(i != j and conf >= 0.6 and m >= 0.30),
            "same": float(i == j) * conf,
            "entry": float(b[j] - a[j]),
            "dual": float(max((np.sort(s, axis=1)[:, -2] > 0.35).mean() for s in (left, right))),
        }
        row.update({f"voice.{w}.{k}": v for k, v in d.items()})
    return row


def extract(text, acoustic, syntax, activity, pauses):
    assert acoustic["sha"] == syntax["sha"] == digest(text)
    rows = language(text, syntax)
    n = len(text)
    start = [None] * n
    end = [None] * n
    words = acoustic["tokens"]

    # Offsets come from the alignment tokenizer. Full-width symbols may be
    # untimed, and half-width kana may normalize or share a source range.
    def norm(s):
        return "".join(c for c in unicodedata.normalize("NFKC", s) if c.isalnum())

    assert norm("".join(t[4] for t in words)) == norm(text)
    assert all(a[0] <= b[0] for a, b in pairwise(words))
    for p, q, s, e, _w in words:
        for j in range(p, q):
            if start[j] is None:
                start[j] = s + (e - s) * (j - p) / (q - p)
            end[j] = s + (e - s) * (j - p + 1) / (q - p)
    assert all(p is not None or not norm(c) for c, p in zip(text, start, strict=True))
    for j in range(n - 2, -1, -1):
        if start[j] is None:
            start[j] = start[j + 1]
    for j in range(1, n):
        if end[j] is None:
            end[j] = end[j - 1]
    for j in range(n):
        if start[j] is None:
            start[j] = end[j]
        if end[j] is None:
            end[j] = start[j]
    for j, (a, b) in enumerate(pairwise(words)):
        p = b[0]
        if not 0 < p < n or a[1] > p:
            continue
        left_end, r = a[3], b[2]
        g = max(0.0, round(r - left_end, 4))
        quiet = max(
            [0.0]
            + [min(r, hi) - max(left_end, lo) for lo, hi in pauses if lo < r and hi > left_end]
        )
        dl, dr = left_end - a[2], b[3] - r
        rows[p].update(
            {
                "time.edge": 1,
                "time.gap": min(g, 2.5),
                "time.short": min(g, 0.5),
                "time.long": g >= 2,
                "time.weak": max(dl, dr) >= 2,
                "time.dl": min(dl, 1.0),
                "time.dr": min(dr, 1.0),
                "time.pre": min(3.0, left_end - words[max(0, j - 3)][2]),
                "time.post": min(3.0, words[min(len(words) - 1, j + 4)][3] - r),
                "vad.quiet": min(quiet, 2.0),
                "vad.ratio": quiet / max(0.001, g),
                "vad.pause": quiet >= 0.29999,
            }
        )
        rows[p].update(speaker(activity, round(left_end * 100), round(r * 100)))
    return dict(x=[{k: v for k, v in row.items() if v} for row in rows], start=start, end=end)


LANG = """
syn.bun syn.sent syn.clause morph.edge morph.final morph.block txt.stop txt.soft
txt.reply txt.end txt.bad syn.linked morph.conj morph.connect
""".split()


VOICE = [
    f"voice.{w}.{c}"
    for w in [12, 32, 64]
    for c in "margin conf shift other diff clear same entry dual".split()
]


TIME = """
time.edge time.weak time.gap time.short time.long time.dl time.dr vad.quiet
vad.ratio vad.pause
""".split()


def lang(x):
    if x.get("txt.stop") or x.get("syn.sent"):
        return 3
    if x.get("syn.clause") or x.get("morph.final") or x.get("morph.conj"):
        return 2
    if x.get("syn.bun"):
        return 1
    return 0


def turn(x):
    return bool(x.get("voice.32.clear"))


def pause(x):
    return x.get("time.gap", 0) >= 0.3


def atom(x):
    return turn(x) or pause(x) or lang(x) == 3


def spans(r):
    n = len(r["text"])
    signal = np.array([atom(row) for row in r["x"]])
    signal[0] = signal[n] = True
    ix = np.arange(n + 1)
    before = np.r_[0, np.maximum.accumulate(np.where(signal, ix, 0))[:-1]]
    after = np.r_[np.minimum.accumulate(np.where(signal, ix, n)[::-1])[::-1][1:], n]
    return before, after


def context(r):
    x = r["x"]
    a = np.asarray(r["start"])
    b = np.asarray(r["end"])
    e, f = spans(r)
    n = len(a)
    t = np.arange(1, n)
    lo = e[t]
    h = f[t]

    def v(s):
        return np.array([float(z.get(s, 0)) for z in x])

    def acc(v):
        s = np.r_[0.0, np.cumsum(v)]
        return s[h] - s[lo + 1]

    ll = t - lo
    rr = h - t
    ls = np.maximum(0.08, b[t - 1] - a[lo])
    rs = np.maximum(0.08, b[h - 1] - a[t])
    delay = np.maximum(0, a[t] - a[lo])
    total = h - lo
    dur = np.maximum(0.08, b[h - 1] - a[lo])
    left = np.maximum(0, t - 30)
    right = np.minimum(n, t + 30)
    speed = (right - left) / np.maximum(0.1, b[right - 1] - a[left])
    gap = v("time.gap")
    local = np.r_[0, np.cumsum(gap)]
    mean = (local[right] - local[left + 1]) / (right - left)
    vals = [
        ll,
        rr,
        total,
        ls,
        rs,
        ll / ls,
        rr / rs,
        16 - ll,
        16 - rr,
        32 - total,
        dur,
        delay,
        abs(ll - rr) / total,
        a[t] - b[t - 1],
        gap[t] / (0.06 + mean),
        total / dur / np.maximum(0.01, speed),
        acc(v("voice.32.clear")),
        acc(v("voice.32.dual")),
        acc(v("vad.quiet")) / dur,
        [lang(z) for z in x[1:-1]],
        ll / total,
        acc(v("txt.reply")),
    ]
    return np.pad(np.column_stack(vals), ((1, 1), (0, 0))).astype(np.float32)


def times(r):
    a = np.array(r["start"])
    b = np.array(r["end"])
    left_frame = np.r_[a[0], b]
    h = np.r_[a, b[-1]]
    return np.rint(left_frame * 100).astype(int), np.rint(h * 100).astype(int)


def sample(array, ix):
    return array[np.clip(ix, 0, len(array) - 1)]


def window(y, left_frame, h, size=64):
    return sample(
        y,
        np.column_stack((left_frame[:, None] + np.arange(-size, 0), h[:, None] + np.arange(size))),
    )


def change(values):
    x = values.reshape(len(values), 2, -1)
    return np.column_stack(
        (
            x.mean(2),
            x.std(2),
            x[:, :, : x.shape[2] // 2].mean(2) - x[:, :, x.shape[2] // 2 :].mean(2),
            np.diff(x.mean(2), axis=1),
        )
    )


def summary(y, hop, r, offset=0.0):
    a, b, c, d = [r[k] - offset for k in "abcd"]

    def span(s, e):
        lo = int(np.clip(round(s / hop), 0, len(y) - 1))
        hi = int(np.clip(round(e / hop), lo + 1, len(y)))
        return y[lo:hi]

    x, z = span(a, b), span(c, d)
    left, h = x.mean(0), z.mean(0)
    # Hellinger distance squared. Missing or unreliable activity attenuates evidence.
    strength = min(1.0, float(left.sum()) / 0.25, float(h.sum()) / 0.25)
    dist = strength * (1.0 - np.sqrt(left * h).sum() / max(1e-9, np.sqrt(left.sum() * h.sum())))
    inside = span(a, d)
    # Separate detector of a second sustained channel anywhere in the cue.
    dur = np.sort(np.maximum(inside - 0.35, 0).sum(0) * hop / 0.65)
    other = min(1.0, float(dur[-2]) / 0.32)
    return max(0.0, float(dist)), other, float(strength), float(dur[-2])


def apply(z, b):
    x = np.column_stack([z[k] for k in b["features"]])
    logits = ((x - b["mean"]) / b["scale"]) @ b["coef"] + b["intercept"]
    return 1 / (1 + np.exp(-logits))
