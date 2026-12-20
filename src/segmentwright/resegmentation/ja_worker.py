"""One offline, CUDA-backed inference process per generation. No API keys or network needed."""

from __future__ import annotations

import contextlib
import json
import sys
import wave
from pathlib import Path


def predict(request: dict, folder: Path) -> dict:
    import numpy as np

    from .integrated import IntegratedEngine, finish

    results, groups = {}, {}
    paths = {
        name: Path(value)
        for name, value in request["paths"].items()
        if name not in ("moss_dir", "moss_lib", "kanaria")
    }
    with IntegratedEngine(**paths) as engine:
        for index, chunk in enumerate(request["chunks"], start=1):
            key = chunk["id"]
            try:
                with wave.open(chunk["wav"], "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
                        16000,
                        1,
                        2,
                    ):
                        raise ValueError("Expected mono 16 kHz signed 16-bit PCM")
                    pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")

                def capture(data, index=index):
                    arrays = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
                    meta = {k: v for k, v in data.items() if k not in arrays}
                    np.savez(
                        folder / f"signal-{index - 1}.npz",
                        meta=json.dumps(meta, allow_nan=False, default=lambda x: x.tolist()),
                        **arrays,
                    )

                results[key] = engine.predict(pcm, chunk["text"], capture=capture)
                groups[key] = (chunk["source"], chunk["offset_ms"])
                print(index, file=sys.__stdout__, flush=True)
            except Exception as exc:
                raise RuntimeError(f"Integrated inference failed in chunk {key}: {exc}") from exc
    return finish(results, groups)


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = predict(
            json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[1]).parent
        )
        Path(sys.argv[2]).write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()),
            encoding="utf-8",
        )
