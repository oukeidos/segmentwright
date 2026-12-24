"""Live, text-free progress shared by the main CLI and standalone Scribe."""

from __future__ import annotations

import sys
import time

from ..logging_utils import format_count, format_duration
from .defaults import DEFAULT_SAMPLE_RATE


def detail(model: str, message: str) -> None:
    print(f"  {model}: {message}", file=sys.stderr, flush=True)


def cache_hit(model: str, count: int) -> None:
    detail(model, f"cache hit ({format_count(count, 'chunk')})")


def _clock(sample: int) -> str:
    minutes, ms = divmod(round(sample * 1000 / DEFAULT_SAMPLE_RATE), 60_000)
    seconds, ms = divmod(ms, 1000)
    return f"{minutes}:{seconds:02d}.{ms:03d}"


class TranscriptionProgress:
    """Keep model loading, first passes and selective retries distinct."""

    def __init__(self, model: str, bounds: list):
        self.model = model
        self.bounds = bounds
        self.done = 0
        self.started = time.monotonic()
        detail(model, f"loading model for {format_count(len(bounds), 'audio chunk')}...")

    def __call__(self, event: str, current: int, total: int) -> None:
        if not 1 <= current <= total:
            return
        if event == "gap":
            detail(self.model, f"checking speech gap {current}/{total}")
            return
        if total != len(self.bounds):
            return
        if event == "batch" and current > self.done + 1:
            detail(self.model, f"transcribing chunks {self.done + 1}-{current}/{total} together...")
        elif event == "decoded" and current == self.done + 1:
            self.done = current
            start, end = self.bounds[current - 1]
            elapsed = time.monotonic() - self.started
            detail(
                self.model,
                f"chunk {current}/{total} transcribed "
                f"({_clock(start)}-{_clock(end)}, {format_duration(elapsed)} elapsed)",
            )
        elif event == "retry":
            detail(self.model, f"retrying chunk {current}/{total}...")
        elif event == "start":
            detail(self.model, f"transcribing chunk {current}/{total}...")
