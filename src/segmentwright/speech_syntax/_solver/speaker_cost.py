"""Soft costs for screens containing more than one speaker.

Infer speaker changes once per audio chunk. A boundary can fall anywhere
between two lexical units, including in the intervening whitespace. A screen
crosses it only when it includes text on *both* sides of that whole interval.
These costs neither create speaker labels nor change mandatory boundaries.
"""

from collections import Counter, defaultdict

# Use the existing cost of spanning a speaker boundary. The manual transition
# cost in the channel model also gives the unit for comparing two paths.
TURN = 1_800_000
_SWITCH = 1.15
_SLACK_MS = 650


def validate_evidence(evidence, n):
    """Check disjoint inclusive slots and bounded charges in a saved analysis."""
    if type(evidence) is not list or len(evidence) >= n:
        raise ValueError("Invalid speaker evidence")
    previous = 0
    for slot in evidence:
        if type(slot) is not list or len(slot) != 4 or any(type(i) is not int for i in slot):
            raise ValueError("Invalid speaker evidence record")
        lo, hi, fee, limit = slot
        if not (
            previous < lo <= hi < n
            and (fee == 0 or TURN <= fee <= 2 * TURN)
            and 0 <= limit < 2**31
            and (fee or limit)
        ):
            raise ValueError("Invalid speaker boundary or cost")
        previous = hi


def speaker_costs(evidence, ms_per_char):
    """Charge the stronger cue once, even if both refer to the same change."""
    costs = []
    for lo, hi, fee, limit in evidence:
        if ms_per_char <= limit:
            fee = max(fee, TURN)
        if fee:
            costs.append((lo, hi, fee))
    return costs


def _observations(view, observations):
    """Count distinct boundary sources and compare labels within each MOSS window."""
    sources = defaultdict(set)
    windows = defaultdict(dict)
    votes = Counter()
    for item in observations:
        if item["ambiguous"] or not item["indices"]:
            continue
        if item["left"]:
            sources[view.after(min(item["indices"]))].add(item["src"])
        if item["right"]:
            sources[view.after(max(item["indices"]) + 1)].add(item["src"])
        if item["src"] == "moss" and item["speaker"]:
            index = int(item["id"].rsplit(".", 1)[1])
            windows[item["window"]][index] = item

    for group in windows.values():
        for index, left in group.items():
            right = group.get(index + 1)
            if right and left["right"] and right["left"]:
                start = min(right["indices"])
                if view.after(max(left["indices"]) + 1) == start:
                    votes[start] += 1 if left["speaker"] != right["speaker"] else -1
    return sources, votes


def _emissions(activity, units, voice):
    """Deduplicate 10 ms frames per unit, cap exposure and allow abstention."""
    import numpy as np

    scores = np.zeros((len(units), activity.shape[1] + 1))
    for row, (start, end) in zip(scores, units, strict=True):
        frames = {
            i
            for intervals in voice[start:end]
            for a, b in intervals
            for i in range(max(0, (a + 5) // 10), min(len(activity), (b + 5) // 10))
        }
        if frames:
            weight = min(6.0, len(frames) / 10)
            row[:-1] = weight * (activity[sorted(frames)].mean(axis=0) - 0.36)
        else:
            row[-1] = 1.4
    return scores


def _changes(scores, transitions):
    """Decode the best channel sequence and its switch margins at each gap.

    Each forward score includes the current emission. The reverse pass adds
    the next emission and all future scores. Maximize the resulting pair
    score separately over definite switches and over all alternatives,
    including transitions to or from the final (unknown) state.
    """
    import numpy as np

    n, states = scores.shape
    active = states - 1
    switch = np.zeros((states, states), dtype=bool)
    switch[:active, :active] = ~np.eye(active, dtype=bool)
    cost = np.zeros((states, states))
    cost[-1, :-1] = cost[:-1, -1] = 0.65
    forward = scores.copy()
    previous = np.empty((n - 1, states), dtype=np.intp)
    for i, penalty in enumerate(transitions):
        cost[switch] = penalty
        paths = forward[i, :, None] - cost
        previous[i] = paths.argmax(axis=0)
        forward[i + 1] += paths.max(axis=0)

    chosen = forward[-1].argmax()
    suffix = scores[-1]
    for i in reversed(range(n - 1)):
        cost[switch] = transitions[i]
        paths = suffix - cost
        before = previous[i, chosen]
        if before != chosen and max(before, chosen) < active:
            pairs = forward[i, :, None] + paths
            margin = pairs[switch].max() - pairs[~switch].max()
            # Bound one switch to at most twice the ordinary speaker charge.
            scale = min(2.0, max(1.0, round(float(margin), 5) / _SWITCH))
            yield i, round(TURN * scale)
        suffix = scores[i] + paths.max(axis=1)
        chosen = before


def _local_limit(activity, left, right, duration, position, size):
    """Highest ms per character leaving the display slack on both sides."""
    from .alignment_index import strong

    if not 0 <= left <= right <= duration:
        return 0

    def channel(start, end):
        frames = activity[max(0, round(start / 10)) : round(end / 10)]
        return strong(frames.mean(axis=0), len(frames)) if len(frames) >= 10 else None

    first = channel(left - 320, left)
    last = channel(right, right + 320)
    if first is None or last is None or first == last:
        return 0
    before = (right - _SLACK_MS) // position
    after = (duration - right - _SLACK_MS) // (size - position)
    return max(0, min(before, after))


def speaker_evidence(x, words, activity, alignment, vad):
    """Return [lo, hi, global charge, local ms/character ceiling] per change."""
    import numpy as np

    from .dependencies import member
    from .speaker_cost_projection import projected_voice
    from .unicode import View, terminal

    view = View(x.text, x.legal)
    if not view.slots:
        return []
    activity = np.asarray(activity, dtype=np.float64)
    if activity.ndim != 2 or activity.shape[1] < 2 or not np.isfinite(activity).all():
        raise ValueError("Invalid channel activity")

    starts = [view.starts[0], *(view.starts[i] for i in view.slots)]
    ends = [*(view.ends[i - 1] for i in view.slots), view.ends[-1]]
    units = list(zip(starts, ends, strict=True))
    voice, times = projected_voice(x, units, alignment, vad)
    scores = _emissions(activity, units, voice)
    sources, votes = _observations(view, x.obs.values())
    words = [list(word) for word in words]
    inside = {p for a, b, *_ in words for p in range(a + 1, b)}
    fixed = x.turns | x.split21
    transitions, candidates = [], []
    for i, k in view.slots.items():
        prev, hi = view.starts[i - 1 : i + 1]
        lo = view.ends[i - 1]
        left, right = x.Z[k]["l"], x.Z[k]["r"]
        if k not in x.turns:
            a, b = x.left[k], x.right[k]
            if a is not None and times[a][1] != x.T[a][1]:
                left = times[a][1]
            if b is not None and times[b][0] != x.T[b][0]:
                right = times[b][0]

        mandatory = any(p in fixed for p in range(lo, hi + 1))
        stop = any(terminal(x.text, p) for p in range(lo, hi))
        bound = any(member(words, prev, hi))
        joined = bool(x.join.get(k))
        # A leading or trailing symbol can be a lexical unit without a speech clock.
        local = 0
        pause = 0.0
        if left is not None and right is not None:
            pause = min(1.0, max(0, right - left) / 500)
            if stop and not (mandatory or joined or bound or k in inside):
                local = _local_limit(activity, left, right, x.D, k, x.N)
        candidates.append((lo, hi, mandatory, local))

        # The same soft transition model is used for every source language.
        # A mandatory boundary still informs attribution on nearby units.
        syntax = (
            0.5 * bound
            + 0.5 * joined
            + 0.75 * (k in inside)
            - 0.35 * stop
            - 0.18 * len(sources[hi])
            - 0.18 * (x.scores[k].get("L") or 0)
        )
        majority = (votes[hi] > 0) - (votes[hi] < 0)
        transitions.append(_SWITCH + syntax - 0.30 * pause - 1.5 * mandatory - 1.8 * majority)

    fees = dict(_changes(scores, transitions))
    return [
        [lo, hi, fees.get(i, 0), limit]
        for i, (lo, hi, mandatory, limit) in enumerate(candidates)
        if not mandatory and (i in fees or limit)
    ]
