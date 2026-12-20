"""Joint layout, time projection and two-line speaker attribution."""

import io
import json
import math
from dataclasses import dataclass
from itertools import pairwise

import joblib
import numpy as np
import torch
from numba import njit
from sklearn.feature_extraction import DictVectorizer

from . import timing
from .features import (
    LANG,
    TIME,
    VOICE,
    apply,
    atom,
    change,
    context,
    extract,
    lang,
    spans,
    summary,
    times,
    turn,
    window,
)
from .fusion import ClipBank, Softline
from .layout import FULL, cost_matrix, span_rows, values, wrap_cost


@dataclass(frozen=True)
class DecoderSettings:
    screen_log_odds: float
    span_cost_scale: float
    time_weight: float
    time_credit: float

    @classmethod
    def load(cls, model_dir):
        from segmentwright.models import verified_bytes

        data = json.loads(verified_bytes(model_dir, "decoder-settings.json"))
        if (
            not isinstance(data, dict)
            or data.keys() != cls.__annotations__.keys()
            or not all(type(v) is float and math.isfinite(v) for v in data.values())
            or data["span_cost_scale"] <= 0
            or data["time_weight"] <= 0
            or data["time_credit"] < 0
        ):
            raise ValueError("Invalid decoder settings")
        return cls(**data)


def features(source):
    speech = source["speech"]
    pauses = [(a[1], b[0]) for a, b in pairwise(speech)]
    r = extract(
        source["text"],
        source["acoustic"],
        source["syntax"],
        source["p"].astype("f"),
        pauses,
    )
    return dict(r, text=source["text"], limit=source["samples"] // 16)


def vad_mask(speech, n):
    mask = np.zeros(n, "f")
    for a, b in speech:
        mask[round(a * 100) : round(b * 100)] = 1
    return mask


def audio(r, y, vad, wave):
    left_frame, h = times(r)
    x = r["x"]
    gap = np.r_[0, np.asarray(r["start"][1:]) - np.asarray(r["end"][:-1]), 0]
    dl = np.maximum(0, np.r_[0, np.array(r["end"]) - r["start"]])
    dr = np.roll(dl, -1)
    a = np.column_stack(
        (
            [not z.get("time.edge") for z in x],
            gap,
            np.log1p(gap.clip(0)),
            dl,
            dr,
            np.minimum(left_frame, 64),
            np.minimum(len(y) - h, 64),
            *[change(window(vad, left_frame, h, z)) for z in [12, 32]],
        )
    )
    wave = wave.astype("f")
    b1 = []
    b4 = []
    for w in (16, 48):
        block = window(wave[:, [0, 1, 2, 3]], left_frame, h, w)
        b1.extend(change(block[:, :, i]) for i in range(4))
        b4.append(change(window(wave[:, 8], left_frame, h, w)))
    dl = np.maximum(0, np.r_[0, np.array(r["end"]) - r["start"]])
    rolling = np.convolve(np.pad(dl, (5, 5), "edge"), np.ones(11) / 11, "valid")
    b1.extend([dl / (rolling + 0.01), np.roll(dl, -1) / (rolling + 0.01)])
    return a.astype("f"), np.column_stack(b1).astype("f"), np.column_stack(b4).astype("f")


def point_vectorizer(model_dir):
    from segmentwright.models import verified_bytes

    columns = json.loads(verified_bytes(model_dir, "point-vocabulary.json"))
    if (
        not isinstance(columns, list)
        or len(columns) != 585
        or not all(isinstance(c, str) and c for c in columns)
        or columns != sorted(set(columns))
        or "llm.medium" not in columns
    ):
        raise ValueError("Invalid point classifier vocabulary")
    # The trained 647-column classifier omits this legacy feature.
    columns.remove("llm.medium")
    return DictVectorizer(dtype=np.float32, sort=False).fit([dict.fromkeys(columns, 1)])


def point_input(vec, r, s, au):
    raw = vec.transform(r["x"]).toarray()
    raw[[0, -1]] = 0
    a, b1, b4 = au
    c = s["C5"][:, 1:]
    summary = np.column_stack([a, b4])
    prob = np.column_stack([s["lang"][:, 1:], c, c.sum(1)])
    feats = np.array([[row.get(col, 0) for col in VOICE + TIME + LANG] for row in r["x"]], "f")
    return (
        np.column_stack([raw, context(r), prob, summary]),
        np.column_stack([summary, feats, prob]),
    )


def span_input(r, s, mask):
    # Compare float16 speaker scores before conversion.
    active = s["p"] > 0.35
    ps = np.pad(
        np.column_stack([mask == 0, active.sum(1) >= 2, active]).cumsum(0),
        ((1, 0), (0, 0)),
    )
    lo, h = spans(r)
    u = np.arange(len(lo))
    d = s["direct"]
    marks = np.column_stack(
        [
            [[atom(x), turn(x), lang(x), x.get("time.gap", 0)] for x in r["x"]],
            u - lo,
            h - u,
            d[:, 1:].sum(1),
            d[:, 2],
            s["lang"][:, 2:].sum(1),
        ]
    )
    j, width = np.tril_indices(len(lo), m=65)
    j, width = j[width > 0], width[width > 0]
    pairs = np.column_stack([j - width, j])
    supp = values(np.asarray(r["start"]), np.asarray(r["end"]), ps, marks, pairs.astype("i"))
    x = np.column_stack([span_rows(r, pairs), supp])
    return j, width, x


@njit
def path(z, base, width, screen_log_odds):
    # Break ties by ascending screen length and wrap offset.
    n = len(z) - 1
    best = np.full(n + 1, -np.inf)
    best[0] = 0.0
    back = np.zeros((n + 1, 2), np.int64)
    for j in range(1, n + 1):
        for d in range(1, min(j, 64) + 1):
            i = j - d
            value = width[d, 0]
            split = 0
            for q in range(1, d):
                v = z[i + q, 1] + width[d, q]
                if v > value:
                    value = v
                    split = i + q
            score = best[i] + base[j, d] + value
            if score > best[j]:
                best[j] = score
                back[j, 0] = i
                back[j, 1] = split
        if j < n:
            best[j] += z[j, 2] - screen_log_odds
    cuts = []
    lines = []
    j = n
    assert np.isfinite(best[n])
    while j:
        if back[j, 1]:
            lines.append(back[j, 1])
        j = back[j, 0]
        if j:
            cuts.append(j)
    return cuts[::-1], lines[::-1]


@njit
def costs(base, layout, span, span_cost_scale):
    for j in range(1, len(layout)):
        for d in range(21, min(j, 64) + 1):
            old = 1.0
            for p in range(max(j - d + 1, j - 20), min(j, j - d + 21)):
                old = min(old, layout[p] + 0.02 * abs(2 * p - 2 * j + d))
            base[j, d] -= old
    return span_cost_scale * (span - base)


def wrap16(cuts, z, base, hard, screen_log_odds):
    axis = [0, *cuts, len(z) - 1]
    if max(np.diff(axis)) > 32:
        return (*path(z, base, hard, screen_log_odds), True)
    lines = []
    for i, j in pairwise(axis):
        d = j - i
        v = hard[d, :d].copy()
        v[1:] += z[i + 1 : j, 1]
        q = int(v.argmax())
        if q:
            lines.append(i + q)
    return cuts, lines, False


def clock(r, cuts, lines, span_rows_selected, au, models, settings):
    # Use only the first 91 span columns for clock estimation.
    a, b = np.array(r["start"]), np.array(r["end"])
    n, limit = len(a), r["limit"]
    j = np.array([*cuts, n])
    i = np.r_[0, j[:-1]]
    d = j - i
    audio = np.column_stack([au[1], au[2], au[0]])
    z = span_rows_selected
    x = np.column_stack([z[:, :91], audio[i], audio[j]])
    t = np.column_stack([m.predict(x) for m in models])
    mix = np.zeros((n + 1, 65, 5), "f")
    mix[j, d, 0] = t[:, 0].clip(0.35, 12)
    mix[j, d, 1] = a[i] + t[:, 1]
    mix[j, d, 2] = b[j - 1] + t[:, 2]
    mix[j, d, 3:] = z[:, [76, 81]]
    trust = np.array(
        [0.75 if not p.get("time.weak") and p.get("time.edge") else 0.38 for p in r["x"]]
    )
    mix[j, d, 1] = trust[i] * mix[j, d, 1] + (1 - trust[i]) * (a[i] - 0.16)
    mix[j, d, 2] = trust[j] * mix[j, d, 2] + (1 - trust[j]) * (
        b[j - 1] + np.clip(z[:, 81] - (b[j - 1] - a[i]), 0, 0.5)
    )
    anchors = np.maximum.accumulate(
        (np.rint(1000 * a) - np.arange(n)).clip(0, limit - n)
    ) + np.arange(n)
    g = timing.grid(anchors.astype("i4"), limit)
    line = np.zeros((n + 1, 65), int)
    line[j, d] = [next((p for p in lines if u < p < v), 0) for u, v in zip(i, j, strict=False)]
    only = timing.restrictions(n, cuts)
    cost, end = timing.options(g, a, b, mix, 0, only)
    rows, _ = timing.decode(
        np.zeros_like(line, dtype="f"),
        line,
        g,
        cost,
        end,
        settings.time_weight,
        settings.time_credit,
        only,
    )
    timing.check(rows, n, limit)
    assert timing.offsets(rows) == (cuts, lines)
    return rows.tolist(), mix[j, d]


def cue(text, i, j, w, start, end):
    return dict(
        i=i,
        j=j,
        p=w,
        start_ms=start,
        end_ms=end,
        lines=[text[i:w], text[w:j]] if w else [text[i:j]],
        speaker_count=None,
        needs_review=True,
        best_guess=None,
        two_speaker_score=None,
        turn=None,
        turn_candidate=w or None,
        overlap=None,
        overlap_score=None,
    )


def post(r, rows, p, modern, lock, *, subset=False):
    out = []
    q = iter(modern)
    key = lock["chosen"]
    assert key == "nemo+modern-plain"
    cut, band = lock["thresholds"][key], lock["bands"][key]
    a, b = r["start"], r["end"]
    text = r["text"]
    for i, j, w, start, end in rows:
        row = cue(text, i, j, w, start, end)
        if w:
            nemo = float(summary(p, 0.01, dict(a=a[i], b=b[w - 1], c=a[w], d=b[j - 1]))[0])
            lang = float(next(q))
            v = float(apply({"nemo": [nemo], "modern-plain": [lang]}, lock["params"][key])[0])
            guess = 1 + int(v >= cut)
            review = abs(v - cut) < band
            row.update(
                speaker_count=None if review else guess,
                needs_review=review,
                best_guess=guess,
                two_speaker_score=round(v, 6),
                turn=w if not review and guess == 2 else None,
                nemo=nemo,
                modern_plain=lang,
            )
        out.append(row)
    assert next(q, None) is None
    if not subset:
        assert "".join("".join(x["lines"]) for x in out) == text
    return out


class Decoder:
    def __init__(self, model_dir, device="cuda"):
        # Import only after the isolated audio overlay is active. Transformers 5
        # uses a different safe_open API than the text subprocess.
        from safetensors.torch import load_file

        from segmentwright.models import verified_bytes

        def verified_model(filename):
            return joblib.load(io.BytesIO(verified_bytes(model_dir, filename)))

        self.device = device
        self.settings = DecoderSettings.load(model_dir)
        self.vec = point_vectorizer(model_dir)
        self.lock = json.loads((model_dir / "compact-lock.json").read_text())
        self.width = np.load(model_dir / "widths.npy", allow_pickle=False)
        d, q = np.indices(self.width.shape)
        self.hard = self.width.copy()
        self.hard[(q > 16) | (d - q > 16)] = -np.inf
        self.tree = verified_model("point.joblib")
        self.span = verified_model("span.joblib")
        self.clock = verified_model("clock.joblib")
        self.net = Softline()
        self.net.load_state_dict(load_file(model_dir / "softline.safetensors"))
        self.net.eval().to(device)
        with np.load(model_dir / "norm.npz", allow_pickle=False) as f:
            self.mean, self.scale = f["mean"], f["scale"]

    @torch.inference_mode()
    def predict(self, s, speaker, *, capture=None):
        r = features(s)
        y = s["p"].astype("f")
        mask = vad_mask(s["speech"], len(y))
        au = audio(r, y, mask, s["wave"])
        x, mat = point_input(self.vec, r, s, au)
        assert np.isfinite(x).all() and x.shape == (len(r["text"]) + 1, 647)
        u, t = (m.decision_function(x) for m in self.tree)
        tree = np.column_stack([u * 0, u - np.logaddexp(0, t), u - np.logaddexp(0, -t)])
        bank = ClipBank(r, s, mask, mat, self.mean, self.scale, self.device)
        raw = torch.cat(
            [self.net(bank, ids) for ids in torch.arange(len(x), device=self.device).split(1024)]
        )
        neural = (raw - raw[:, :1]).cpu().numpy()
        neural[[0, -1]] = 0
        z = 0.5 * (tree + neural)
        j, d, sx = span_input(r, s, mask)
        span = np.zeros((len(x), 65))
        span[j, d] = self.span.decision_function(sx).clip(-4, 4)
        base = costs(
            cost_matrix(r, FULL),
            np.array([wrap_cost(v, FULL) for v in r["x"]]),
            span,
            self.settings.span_cost_scale,
        )
        cuts, lines = path(z, base, self.width, self.settings.screen_log_odds)
        cuts, lines, fallback = wrap16(cuts, z, base, self.hard, self.settings.screen_log_odds)
        axis = np.array([0, *cuts, len(x) - 1])
        idx = np.zeros_like(span, dtype=int)
        idx[j, d] = np.arange(len(j))
        rows, mix = clock(
            r, cuts, lines, sx[idx[axis[1:], np.diff(axis)]], au, self.clock, self.settings
        )
        if capture is not None:
            # Only the initial layout can reuse these F4 predictions.
            capture(dict(s, initial_mix=mix))
        txt = r["text"]
        pairs = [dict(u=txt[i:p], v=txt[p:j]) for i, j, p, *_ in rows if p]
        cues = post(r, rows, y, speaker(pairs) if pairs else [], self.lock)
        return dict(
            cuts=cuts,
            lines=lines,
            F4=rows,
            cues=cues,
            fallback=fallback,
            limit=r["limit"],
        )


def finish(results, groups, protect=True):
    """groups[k]=(source_id, absolute clip offset in ms), result times remain relative."""
    raw = {k: o["F4"] for k, o in results.items()}
    joined = (
        timing.connect(raw, {k: (*groups[k], o["limit"]) for k, o in results.items()})
        if protect
        else raw
    )
    for k, o in results.items():
        o["clock"] = joined[k]
        for cue, (i, j, p, a, b) in zip(o["cues"], joined[k], strict=True):
            assert (cue["i"], cue["j"], cue["p"]) == (i, j, p)
            cue.update(start_ms=a, end_ms=b)
    return results


def recalculate(signal, form, models, settings):
    """Run F4 on exactly the spans retained by the layout editor."""
    if len(signal["text"]) == 1:
        tokens = signal["acoustic"]["tokens"]
        a, b = round(tokens[0][2] * 1000), round(tokens[-1][3] * 1000)
        return dict(draft=[[0, 1, 0, a, b]], mix=[[(b - a) / 1000, a / 1000, b / 1000, 0, 0]])
    features_in = features(signal)
    y = signal["p"].astype("f")
    mask = vad_mask(signal["speech"], len(y))
    au = audio(features_in, y, mask, signal["wave"])
    j, d, sx = span_input(features_in, signal, mask)
    lookup = {(int(v - w), int(v)): i for i, (v, w) in enumerate(zip(j, d, strict=True))}
    selected = [lookup[i, end] for i, end, *_ in form]
    draft, mix = clock(
        features_in,
        [row[1] for row in form[:-1]],
        [row[2] for row in form if row[2]],
        sx[selected],
        au,
        models,
        settings,
    )
    return dict(draft=draft, mix=mix.tolist())
