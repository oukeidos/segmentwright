"""Compare a marked exchange with two separately timed captions at the same turn."""

from dataclasses import dataclass

from . import joint_time


def candidates(data, path):
    """Use source offsets so a prior split cannot shift another candidate's index."""
    for key, rows in path.items():
        tokens = data[key]["tokens"]
        for i, j, turn, _, _, marked in rows:
            if not marked or not i < turn < j:
                continue
            left = next((r for r in reversed(tokens) if r[0] < turn and r[1] > i), None)
            right = next((r for r in tokens if r[0] < j and r[1] > turn), None)
            if left and right and right[2] - left[3] >= 800:
                yield key, i, turn, j, right[2], right[2] - left[3]


@dataclass(frozen=True)
class Exposure:
    lost: int
    lead: int
    linger: int
    reveal: int
    shortest: int
    fastest: float
    cost: float


def exposure(x, rows, prior, index, count, reply_start, gap):
    """Measure only the exchange. Unrelated cue motion is charged separately."""
    lost = lead = linger = short = timing = 0
    durations, speeds = [], []
    for n in range(index, index + count):
        i, j, _, start, end, _ = rows[n]
        duration = end - start
        durations.append(duration)
        speeds.append(round(1000 * (j - i) / duration, 2))
        short += max(0, 1000 - duration)
        reliable = [
            (a, b) for lo, hi, a, b, _ in x["tokens"] if i <= lo and hi <= j and 0 < b - a <= 1600
        ]
        if reliable:
            lead += max(0, reliable[0][0] - start - 400)
            linger += max(0, end - reliable[-1][1] - 600)
            for a, b in reliable:
                lost += b - a - max(0, min(b, end) - max(a, start))
        timing += joint_time.display_loss(x, prior, n, start, end)

    # A shared screen can give away the reply even with a well-timed first line.
    reveal = max(0, min(reply_start - rows[index][3] - 350, gap)) if count == 1 else 0
    density = round(90 * sum(max(0, speed - 10) for speed in speeds))
    cost = 6 * lost + 1.45 * reveal + 2.5 * short + density + lead + 0.55 * linger + 0.17 * timing
    return Exposure(lost, lead, linger, reveal, min(durations), max(speeds), cost)


def decision(before, after, motion):
    """Apply the safety limits before trading a pause against reading time."""
    if motion > 160:
        return "neighbors"
    if after.shortest < 850 or after.fastest > 13:
        return "reading"
    if after.lost > before.lost:
        return "coverage"
    if after.lead > before.lead + 120 or after.linger > before.linger + 240:
        return "margins"
    if after.reveal >= before.reveal or after.cost + 0.35 * motion + 300 > before.cost:
        return "gain"
    return "split"
