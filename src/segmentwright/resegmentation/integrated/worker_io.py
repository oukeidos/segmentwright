"""Pipes for the local CPU parser and the separately versioned text encoder."""

import io
import json
import os
import subprocess
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector

import numpy as np

from ..ja_progress import progress_pipe


def response(proc, name, timeout=180):
    """Bound the wait for each new reply on POSIX, where pipes support polling."""
    if os.name == "posix":
        with DefaultSelector() as selector:
            selector.register(proc.stdout, EVENT_READ)
            if not selector.select(timeout):
                raise TimeoutError(f"{name} worker did not answer within {timeout}s")
    return proc.stdout


@contextmanager
def child(python, script, *args, cpu=False, progress=False):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="")
    with progress_pipe() if progress else nullcontext(()) as fds:
        proc = subprocess.Popen(
            [python, "-Bu", Path(__file__).with_name(script), *args, *map(str, fds)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=fds,
            env=env,
        )
    try:
        if response(proc, script).readline().strip() != b"ready":
            raise RuntimeError(f"Could not initialize {script}")
        yield proc
    finally:
        with suppress(BrokenPipeError):
            proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def request(proc, value):
    try:
        proc.stdin.write((json.dumps(value) + "\n").encode())
        proc.stdin.flush()
    except BrokenPipeError as exc:
        raise RuntimeError("Local text worker exited before receiving input") from exc


def text_features(proc, value):
    request(proc, value)
    stream = response(proc, "ModernBERT")
    # Only the first wait uses select, since reading a header can prefetch the payload.
    header = stream.read(8)
    if len(header) != 8:
        raise RuntimeError("ModernBERT worker exited before sending a complete header")
    n = int.from_bytes(header, "little")
    if not 0 < n <= 128 * 1024 * 1024:
        raise RuntimeError("Invalid ModernBERT response size")
    data = stream.read(n)
    if len(data) != n:
        raise RuntimeError("Truncated ModernBERT response")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return dict(f)
