import unicodedata as ud
import wave

import numpy as np

from .normalize import surface
from .source import meta, pairs, wav


def opening(c):
    return ud.category(ud.normalize("NFKC", c)[0]) in ("Ps", "Pi")


def project(t, g):
    u = set(g["unknown"])
    n = len(t)
    cuts = {0, n} | {i for i, w in g["units"]}
    R = []
    for a in sorted(u):
        if a - 1 in u:
            continue
        b = a + 1
        while b in u:
            b += 1
        if a not in cuts or b not in cuts or any(c.isalnum() or c.isspace() for c in t[a:b]):
            continue
        if not a:
            p = 0
        elif b == n:
            p = b
        else:
            p = b
            while p > a and opening(t[p - 1]):
                p -= 1
        assert p in cuts
        R.append([a, b, p])
        for j in range(a, b):
            assert g["M"][j][0] == g["M"][j][1]
            h = g["M"][a - 1][1] if j < p else g["M"][b][0]
            g["M"][j] = [h, h]
    E = {int(i): v for i, v in g["edges"].items()}
    alias = {}
    for a, b, p in R:
        for j in range(a, b + 1):
            if j != p:
                alias[str(j)] = p
        if a and b < n:
            v = E.pop(a)
            assert v[-1] == b and p not in E
            assert g["M"][p - 1][1] == v[0] and g["M"][p][0] == v[1]
            E[p] = v
    g.update(edges=dict(sorted(E.items())), aliases=alias, runs=R)
    return g


def side(x, seg, m):
    y = x[max(0, round(seg[0] / 10)) : max(0, round(seg[1] / 10))]
    if len(y) < 10:
        return [None] * 3
    f = y[y[:, 2] > 0, 2]
    a = y[y[:, 0] > -47, 0]
    return [
        round(float(np.median(f)), 2) if len(f) >= 6 else None,
        round(float(np.median(a)), 2) if len(a) >= 8 else None,
        round(len(f) / len(y), 3),
    ]


def frames(h):
    with wave.open(str(wav(h))) as f:
        y = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
    q = np.lib.stride_tricks.sliding_window_view(np.pad(y, (320, 320)), 640)[::160]
    result = []
    for off in range(0, len(q), 512):
        x = q[off : off + 512]
        x = x - x.mean(1)[:, None]
        energy = 10 * np.log10(1e-12 + (x * x).mean(1))
        s = np.pad(np.cumsum(x * x, 1), ((0, 0), (1, 0)))
        ac = np.fft.irfft(abs(np.fft.rfft(x, 2048)) ** 2)[:, :231]
        corr = ac / np.sqrt(np.maximum(1e-10, s[:, 640::-1][:, :231] * (s[:, 640:] - s[:, :231])))
        local = corr[:, 40:230]
        peak = (local >= corr[:, 39:229]) & (local >= corr[:, 41:231])
        lag = np.argmax(np.where(peak, local, 0), axis=1) + 40
        strength = corr[np.arange(len(x)), lag]
        hz = np.where((strength >= 0.65) & (energy >= -47), 16000 / lag, 0)
        result.append(np.stack([energy, strength, hz], 1))
    return np.concatenate(result)


def mapgeo(k, t, tokens):
    n = len(t)
    last = 0
    m = [None] * n
    conflicts = []
    interp = []
    unknown = []
    d = meta[k]
    e = {}
    for i, j, a, b, _ in tokens:
        assert 0 <= i < j <= n
        if a < last or b < a or b > d["ms"]:
            conflicts.append([i, j, a, b, last])
        a = max(last, min(d["ms"], a))
        b = max(a, min(d["ms"], b))
        last = b
        for u in range(i, j):
            m[u] = [
                round(a + (b - a) * (u - i) / (j - i)),
                round(a + (b - a) * (u - i + 1) / (j - i)),
            ]
        interp += list(range(i + 1, j))
    for u in range(n):
        if m[u] is None:
            a = m[u - 1][1] if u else next(q[0] for q in m if q)
            m[u] = [a, a]
            unknown.append(u)
    for left_index, r in pairs(tokens):
        i = left_index[1]
        j = r[0]
        assert i <= j
        a = m[i - 1][1]
        b = m[j][0]
        e[str(i)] = [a, b, b - a, None, None, None, j]
    return project(
        t,
        dict(
            T=d["ms"],
            units=surface(t),
            M=m,
            edges=e,
            unknown=unknown,
            interpolated=interp,
            conflicts=conflicts,
        ),
    )
