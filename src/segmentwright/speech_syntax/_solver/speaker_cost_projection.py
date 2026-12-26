"""Recover voiced time assigned to punctuation for channel scoring only."""

from collections import defaultdict
from itertools import pairwise
from unicodedata import category

from .graph import union


def _aligned_units(x, alignment):
    """Find unambiguous lexical spans with their original alignment clocks."""
    result = {}
    previous = 0
    for start, end, begin, finish, *_ in alignment:
        if not 0 <= start < end <= x.N:
            raise ValueError("Invalid aligned text range")
        begin = max(previous, min(begin, x.D))
        previous = finish = max(begin, min(finish, x.D))
        indices = [i for i in range(start, end) if x.text[i].isalnum()]
        if not indices:
            continue
        span = indices[0], indices[-1] + 1
        result[span] = None if span in result else (start, end, begin, finish)
    return result


def _expansions(x, units, alignment):
    original = _aligned_units(x, alignment)
    turns = [(int(k), a, b) for k, (a, b) in x.raw["turns"].items()]
    for lo, hi in units:
        token = original.get((lo, hi))
        if not token:
            continue
        start, end, begin, finish = token
        affixes = x.text[start:lo] + x.text[hi:end]
        if not affixes or not all(category(c).startswith("P") for c in affixes):
            continue
        # Do not override an earlier correction to any part of this token.
        cuts = [round(begin + (finish - begin) * i / (end - start)) for i in range(end - start + 1)]
        if any(tuple(x.T[start + i]) != (a, b) for i, (a, b) in enumerate(pairwise(cuts))):
            continue
        left, right = x.T[lo][0], x.T[hi - 1][1]
        if left >= right:
            continue
        # Keep the extra time only on sides free of an existing turn.
        if any(k <= lo and b > begin and a < left for k, a, b in turns):
            begin = left
        if any(k >= hi and a < finish and b > right for k, a, b in turns):
            finish = right
        if (begin, finish) != (left, right):
            yield lo, hi, left, right, begin, finish


def _unmasked(vad, holes):
    """Yield speech intervals excluding gaps marked by the aligner."""
    for start, end in vad:
        for a, b in holes:
            if a >= end:
                break
            if start < a:
                yield start, a
            start = max(start, b)
        if start < end:
            yield start, end


def projected_voice(x, units, alignment, vad):
    """Return lexical support and timing views without altering the display clock."""
    changes = list(_expansions(x, units, alignment))
    if not changes:
        return x.voice, x.T
    voice, times = x.voice.copy(), x.T.copy()
    support = {}
    for item in x.raw["support"]:
        for i in range(item["start"], item["end"]):
            support[i] = item["support"]
    fixed = defaultdict(list)
    for indices, observations in x.raw["fixed_support"]:
        for i in indices:
            for _, _, intervals, _ in observations:
                fixed[i].extend(intervals)

    voiced = list(_unmasked(vad, x.raw["holes"]))
    for lo, hi, left, right, begin, finish in changes:
        extra = [
            (max(a, s), min(b, e))
            for a, b in ((begin, left), (right, finish))
            for s, e in voiced
            if a < b and a < e and b > s
        ]
        for i in range(lo, hi):
            a, b = (round(begin + (t - left) * (finish - begin) / (right - left)) for t in x.T[i])
            if (a, b) == tuple(x.T[i]):
                continue
            times[i] = (a, b)
            voice[i] = union(
                (max(a, s), min(b, e))
                for intervals in (support.get(i, ()), fixed[i], extra)
                for s, e in intervals
            )
    return voice, times
