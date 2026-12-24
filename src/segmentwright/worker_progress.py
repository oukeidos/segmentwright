"""Small, private progress channel for isolated workers. Never forward model logs."""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_KEY = "SEGMENTWRIGHT_PROGRESS_FD"
_EVENT = re.compile(rb"([a-z_]{1,32}) ([0-9]{1,10}) ([0-9]{1,10})\n")
Receiver = Callable[[str, int, int], None]


def emit(event: str, current: int, total: int) -> None:
    """Send one atomic status record. Diagnostics must not affect inference."""
    fd = os.environ.get(_KEY)
    if fd is not None:
        try:
            os.write(int(fd), f"{event} {current} {total}\n".encode("ascii"))
        except (OSError, ValueError):
            pass


@contextmanager
def forward(env: dict[str, str], callback: Receiver | None) -> Iterator[tuple[int, ...]]:
    """Pass only the progress writer to a child. Preserve stdout, logs and timeouts."""
    if callback is None or os.name != "posix":
        yield ()
        return
    read_fd, write_fd = os.pipe()

    def receive():
        with os.fdopen(read_fd, "rb") as reader:
            for line in reader:
                if line == b"\n":
                    return
                match = _EVENT.fullmatch(line)
                if match:
                    event, done, size = match.groups()
                    current, total = int(done), int(size)
                    if current <= total:
                        try:
                            callback(event.decode("ascii"), current, total)
                        except (OSError, ValueError):
                            # A closed console must not block the worker.
                            return

    previous = env.get(_KEY)
    env[_KEY] = str(write_fd)
    listener = threading.Thread(target=receive, name="worker-progress", daemon=True)
    listener.start()
    try:
        yield (write_fd,)
    finally:
        if previous is None:
            env.pop(_KEY, None)
        else:
            env[_KEY] = previous
        # The child has exited. Do not wait for any inherited writer in grandchildren.
        try:
            os.write(write_fd, b"\n")
        except BrokenPipeError:
            pass
        finally:
            os.close(write_fd)
        listener.join()
