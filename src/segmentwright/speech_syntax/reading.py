"""Shared reading-time limits for timing optimization and final SRT validation."""

from ..subtitle_spec import Layout


def allowance(length: int, rate: int, layout: Layout, *, edge: bool) -> int:
    """Extra milliseconds available to recover a late start or an early cut."""
    if layout.strict_cps:
        return 0
    applied = length * rate
    nominal = length * layout.ms_per_char
    # Count any chunk-wide speed increase against the individual cue allowance.
    room = min(200, applied // 10, max(0, applied - nominal + nominal // 10))
    # Bound the part of every 2- or 3-cue window that crosses a chunk boundary.
    return min(room, applied // 20) if edge else room


def validate_adjustments(clock, declared, rate: int, layout: Layout) -> None:
    """Check each actual shortfall and its neighbors, including compact layouts."""
    if type(declared) is not list or len(declared) != len(clock):
        raise ValueError("Invalid cue timing adjustments")
    for n, ((a, b, _, start, end), loss) in enumerate(zip(clock, declared, strict=True)):
        if (
            type(loss) is not int
            or loss != max(0, (b - a) * rate - (end - start))
            or loss > allowance(b - a, rate, layout, edge=n in (0, len(clock) - 1))
            or (loss and end - start < 1000)
        ):
            raise ValueError(f"Invalid speech cue timing adjustment at character {a}")
        for size in (2, 3):
            left = n + 1 - size
            if left >= 0 and sum(declared[left : n + 1]) > (b - clock[left][0]) * rate // 20:
                raise ValueError("Excessive reading time reduction across adjacent cues")
