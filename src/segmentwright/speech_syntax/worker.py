"""CPU search stages and the persistent, isolated Cohere verification process.

The parent creates a fresh, access-restricted working directory. Acoustic and
layout binaries are internal to that single invocation. Reusable analysis is
validated and reconstructed from data-only records by the parent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..worker_progress import emit


class Answers:
    """Recognize each distinct slice at most once within this chunk."""

    def __init__(self, process: subprocess.Popen, wave: Path):
        self.process = process
        self.wave = wave
        self.answers: dict[tuple[int, int], str] = {}

    def ask(self, cuts):
        cuts = [tuple(cut) for cut in cuts]
        missing = list(dict.fromkeys(cut for cut in cuts if cut not in self.answers))
        if missing:
            emit("checks", len(self.answers), len(self.answers) + len(missing))
            request = json.dumps([str(self.wave), missing])
            self.process.stdin.write(request.encode() + b"\n")
            self.process.stdin.flush()
            response = self.process.stdout.readline()
            if not response:
                raise RuntimeError("Cohere verification worker stopped")
            results = json.loads(response)
            if not isinstance(results, list) or not all(isinstance(t, str) for t in results):
                raise RuntimeError("Invalid Cohere verification response")
            self.answers.update(zip(missing, results, strict=True))
        return {cut: self.answers[cut] for cut in cuts}


def _observe(
    host: Path, manifest: dict, device: str = "cuda", batch_size: int | None = None
) -> None:
    from ._solver import observe

    here = Path(__file__).resolve().parent
    command = [
        str(host / "env/bin/python"),
        "-IB",
        str(here / "relisten.py"),
        str(here.parent / "scribe/cohere"),
        str(host / "model"),
        manifest["language"],
        device,
        "" if batch_size is None else str(batch_size),
    ]
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        try:
            keys = manifest["keys"]
            for index, key in enumerate(keys, 1):
                wave = Path.cwd() / "raw/front/speech" / key / "voice.wav"
                observe.hear(key, Answers(process, wave))
                emit("observe", index, len(keys))
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Cohere verification did not finish normally")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Speech search requires invariant checks")
    os.umask(0o077)
    stage, host, key, *options = sys.argv[1:]
    manifest = json.loads(Path("chunks.json").read_bytes())
    if stage == "observe":
        device, batch_size = options or ("cuda", "")
        _observe(Path(host), manifest, device, int(batch_size) if batch_size else None)
        return
    if key not in manifest["keys"] or not key.isdecimal():
        raise ValueError("Unknown speech chunk")
    if stage in ("display", "syntax"):
        from ._solver.capacity import DisplayCapacityError

        try:
            _layout(stage, key)
        except DisplayCapacityError as exc:
            Path("errors").mkdir(exist_ok=True)
            (Path("errors") / f"{key}.json").write_text(
                json.dumps({"message": str(exc)}), encoding="utf-8"
            )
            raise
    elif stage == "acoustics":
        from ._solver import editor, observe

        observe.derive(key)
        editor.sound(key)
    else:
        raise ValueError("Unknown speech stage")


def _layout(stage: str, key: str) -> None:
    if stage == "display":
        from ._solver import editor, profile

        if profile.manifest.get("legacy_layout"):
            editor.render(key, profile.primary)
        else:
            from ._solver import compose

            compose.prepare(
                key, profile.primary, profile.D / "layout", profile.D / "acoustics/local"
            )
    elif stage == "syntax":
        from ._solver import profile

        if profile.manifest.get("legacy_layout"):
            from ._solver import finalize

            finalize.run(key)
        else:
            from ._solver import layout

            layout.run(key)
    else:
        raise ValueError("Unknown speech stage")


if __name__ == "__main__":
    main()
