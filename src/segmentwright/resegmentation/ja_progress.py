"""Progress on worker stdout. Keep this module usable by the isolated MOSS script."""

import os
import sys
from contextlib import contextmanager
from time import monotonic

# Only fixed labels and counts may reach the console, never worker log text.
_MESSAGES = {
    "alignment": {
        "audio": "Speech alignment by chunk",
        "language": "Releasing audio models and loading ModernBERT",
        "text": "ModernBERT models loaded",
        "draft": "Generating draft subtitles",
    },
    "moss": {"windows": "MOSS windows"},
    "editing": {
        "mapping": "Matching MOSS speech to the transcript",
        "speaker": "Speaker candidate review by chunk",
        "joint": "Optimizing joint timing",
        "loading": "Loading Kanaria",
        "checks": "Kanaria checks",
        "review": "Verifying timing and reviewing edits (3H)",
        "replies": "J2 reply candidates",
        "validate": "Validating edited cues",
    },
}
_PHASES = {
    "alignment": "1/3 Alignment and draft",
    "moss": "2/3 MOSS audio analysis",
    "editing": "3/3 Editing and validation",
}
_LOAD = {
    "alignment": "Loading alignment and draft models (Cohere, Nemotron, Softline)",
    "moss": "Loading MOSS",
    "editing": "Loading editing models and inputs",
}


def emit(event, current=0, total=0):
    print("ja-progress", event, current, total, file=sys.__stdout__, flush=True)


@contextmanager
def progress_pipe():
    """Forward status without mixing it into a nested worker's JSON or binary stdout."""
    if os.name != "posix":
        yield ()
        return
    fd = os.dup(sys.__stdout__.fileno())
    try:
        yield (fd,)
    finally:
        os.close(fd)


class IntegratedProgress:
    """Keep the existing integer chunk callback and add worker-local status lines."""

    def __init__(self, reporter, stage, chunks):
        self.reporter = reporter
        self.stage = stage
        self.chunks = chunks

    def __call__(self, current):
        self.reporter.stage_progress(self.stage, current, self.chunks)

    def start(self, worker):
        self.started = monotonic()
        self.last = {}
        self.reporter.detail(f"{_PHASES[worker]} - {_LOAD[worker]}")

    def receive(self, worker, line):
        fields = line.split()
        if len(fields) != 4 or fields[0] != "ja-progress":
            return
        _, event, done, size = fields
        label = _MESSAGES[worker].get(event)
        if not label or not all(s.isdecimal() and len(s) <= 10 for s in (done, size)):
            return
        current, total = int(done), int(size)
        if current > total or (
            total and event not in ("audio", "text", "windows", "speaker", "checks", "replies")
        ):
            return
        if event in self.last:
            previous, expected = self.last[event]
            if current <= previous or total != expected:
                return
        self.last[event] = current, total
        if total:
            # Suppress fast bursts from large numbers of tiny speaker chunks.
            if event == "speaker" and current != total and current % ((total + 19) // 20):
                return
            label += f" {current}/{total}"
        elif event in ("checks", "replies"):
            label += " skipped (none)"
        self.reporter.detail(label)

    def finish(self, worker):
        self.reporter.detail(f"{_PHASES[worker]} completed in {monotonic() - self.started:.1f}s")
