"""Boundary costs and voice anchors shared by all possible screens."""

from bisect import bisect_left
from collections import defaultdict

import numpy as np

from .dependencies import member
from .unicode import View, terminal

INSIDE = 3_000_000
BOND = 1_150_000
PRIORITY = 50_000_000


def speaker_pairs(x):
    """For each end, identify the latest start that still mixes two voices.

    Speaker IDs are local to a MOSS window. Track the last index for each
    voice *before* ingesting the next group of simultaneous observations.
    """
    windows = defaultdict(lambda: defaultdict(set))
    for obs in x.obs.values():
        if obs["src"] != "moss" or obs["ambiguous"] or obs.get("speaker") in ("", None):
            continue
        for i in obs["indices"]:
            windows[obs["window"]][i].add(obs["speaker"])
    limit = np.zeros(x.N + 1, dtype=np.int64)
    for indices in windows.values():
        recent = {}
        for i, voices in sorted(indices.items()):
            for other, j in recent.items():
                if len(voices) > 1 or other not in voices:
                    limit[i + 1] = max(limit[i + 1], j + 1)
            for voice in voices:
                recent[voice] = i
    return np.maximum.accumulate(limit)


def _response_onsets(x, view, within, fixed, starts):
    """Protect a short response whose two edges share conflicting observations."""
    contrary = {event["id"] for event in x.events if event["contrary"]}
    pairs = defaultdict(set)
    for p in x.suspect:
        for a, b, different, *_ in x.flank.get(p, ()):
            if different:
                pairs[a, b].add(p)
    known = {view.after(p) for p in fixed}
    for (a, _), positions in pairs.items():
        if len(positions) < 2:
            continue
        p, stop = min(positions), max(positions)
        if p not in x.legal or p in fixed or p in within or x.join.get(p):
            continue
        left, right = view.before(p), view.after(p)
        if left is None or right is None or right >= stop or right in known:
            continue
        if x.Z[p]["g"] < 350 and a not in contrary and stop not in x.turns:
            continue
        if (x.scores[p]["L"] or 0) >= 0.6 or any(
            terminal(x.text, j) for j in range(left + 1, right)
        ):
            starts[p] = max(x.T[right][0], x.Z[p]["r"] or 0)


def speech_boundaries(x, words):
    """Place one onset per lexical gap, preserving mandatory boundaries."""
    view = View(x.text, x.legal)
    fixed = x.turns | x.split21
    words = [list(word) for word in words]
    within = {p for a, b, *_ in words for p in range(a + 1, b)}
    fees = np.zeros(x.N + 1, dtype=np.int64)
    starts = np.zeros_like(fees)
    paths = x.alternatives["paths"]
    winners = {}

    def supported(index, step):
        while True:
            cur = view.starts[index]
            if x.voice[cur]:
                return True
            index += step
            if not 0 <= index < len(view.starts):
                return False
            a, b = sorted((cur, view.starts[index]))
            gap = range(a + 1, b + 1)
            if any(p in fixed or x.Z[p]["g"] >= 650 for p in gap):
                return False
            if any(x.join.get(p) for p in gap):
                return True

    for p in x.legal:
        a, b = view.before(p), view.after(p)
        if a is None or b is None:
            continue
        if p in within:
            fees[p] = INSIDE
        if p not in fixed and p not in x.hard and x.Z[p]["g"] < 650:
            rel = member(words, a, b)
            if any(rel):
                fees[p] = INSIDE if rel[0] else fees[p] + BOND
        votes = sum(p in pins for _, pins in paths)
        if p not in fixed and not (votes and x.Z[p]["g"] >= 650 and x.Z[p]["q"] >= 350):
            continue
        onset = max(x.T[b][0], x.Z[p]["r"] or 0)
        if p in fixed:
            starts[p] = onset
        else:
            winners[b] = max(winners.get(b, (0, 0, 0)), (onset, votes, -p))
    occupied = {view.after(p) for p in fixed}
    for b, (onset, _, neg) in winners.items():
        if b in occupied:
            continue
        p = -neg
        j = bisect_left(view.starts, b)
        if p not in within or (supported(j - 1, -1) and supported(j, 1)):
            starts[p] = onset
    _response_onsets(x, view, within, fixed, starts)
    return fees, starts


def voice_intervals(x):
    """Pack voiced parts of alphanumerics into a flat interval table."""
    spans = []
    offsets = [0]
    for char, voice in zip(x.text, x.voice, strict=True):
        if char.isalnum():
            spans.extend((a, b) for a, b in voice if b > a)
        offsets.append(len(spans))
    return np.asarray(spans, dtype=np.int64).reshape(-1, 2), np.asarray(offsets, dtype=np.int64)
