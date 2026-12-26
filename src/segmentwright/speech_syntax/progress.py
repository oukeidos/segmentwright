"""Report editor work inside the pipeline's single segmentation stage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic

from ..logging_utils import ConsoleReporter, format_count, format_duration
from ..worker_progress import Receiver

_PHASES = {
    "cohere": "Cohere speech alignment",
    "nemotron": "Nemotron speaker analysis",
    "moss": "MOSS audio analysis",
    "horizon": "Horizon Small punctuation scoring",
    "observe": "Cohere re-listening",
    "layout": "Acoustic timing and speaker boundaries",
    "udmono": "UDMono dependency parsing",
    "syntax": "Global layout and timing",
}


class IntegratedProgress:
    """Retain the integer callback for completed, validated chunks."""

    def __init__(self, reporter: ConsoleReporter, stage: str, chunks: int):
        self.reporter = reporter
        self.stage = stage
        self.chunks = chunks

    def __call__(self, current: int) -> None:
        self.reporter.stage_progress(self.stage, current, self.chunks)


@contextmanager
def phase(status: IntegratedProgress | None, name: str) -> Iterator[Receiver | None]:
    """Accept only known counts from this phase, never text from the worker."""
    if status is None:
        yield None
        return

    label = _PHASES[name]
    title = f"{list(_PHASES).index(name) + 1}/{len(_PHASES)} {label}"
    detail = status.reporter.detail
    chunks = status.chunks
    started = monotonic()
    detail(f"{title}...")
    tasks = (
        {"acoustics": "Acoustic timing", "display": "Speaker boundaries"}
        if name == "layout"
        else {name: label}
    )
    done: dict[str, int] = {}
    last_update: dict[str, float] = {}

    def receive(event: str, current: int, total: int) -> None:
        if not 0 <= current <= total or not total:
            return
        completed = done.get(name, 0)
        if event in tasks:
            if total != chunks or current <= done.get(event, -1):
                return
            done[event] = current
            count = format_count(total, "chunk")
            line = f"{tasks[event]}: {current}/{count} complete"
        elif name == "moss" and event == "windows" and completed < chunks:
            if total == 1 or current == total:
                return
            line = f"MOSS chunk {completed + 1}/{chunks}, windows {current}/{total}"
        elif name == "observe" and event == "checks" and completed < chunks:
            if current == total:
                return
            count = format_count(total - current, "window")
            line = f"Cohere chunk {completed + 1}/{chunks}, re-listening to {count}"
        else:
            return
        # Keep intermediate updates on slow runs without flooding the console on fast ones.
        now = monotonic()
        milestone = event in tasks and current in (1, total)
        if not milestone and event in last_update and now - last_update[event] < 2:
            return
        last_update[event] = now
        detail(f"{line} ({format_duration(now - started)} elapsed)")

    yield receive
    detail(f"{title} completed in {format_duration(monotonic() - started)}")
