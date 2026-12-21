"""One offline, CUDA-backed inference process per generation. No API keys or network needed."""

from __future__ import annotations

import contextlib
import json
import sys
import wave
from pathlib import Path


def save_signal(path, data):
    """Keep the F4 and speaker inputs. Softline's dense context ends here."""
    save_features(path, {k: v for k, v in data.items() if k not in ("co", "c5", "C5")})


def save_features(path, keep):
    import numpy as np

    arrays = {k: v for k, v in keep.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in keep.items() if k not in arrays}
    np.savez(
        path,
        meta=json.dumps(meta, allow_nan=False, default=lambda x: x.tolist()),
        **arrays,
    )


def load_features(path, text):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        data = json.loads(z["meta"].item())
        if data["text"] != text:
            raise ValueError("Mismatched acoustic transcript")
        data.update({k: z[k] for k in z if k != "meta"})
    path.unlink()
    return data


def predict(request: dict, folder: Path) -> dict:
    import numpy as np

    from .integrated import IntegratedEngine, finish
    from .ja_progress import emit

    results, groups = {}, {}
    paths = {
        name: Path(value)
        for name, value in request["paths"].items()
        if name not in ("moss_dir", "moss_lib", "kanaria")
    }
    with IntegratedEngine(**paths) as engine:
        chunks = request["chunks"]
        emit("audio", 0, len(chunks))
        for index, chunk in enumerate(chunks, start=1):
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

                save_features(
                    folder / f"audio-{index}.npz", engine.prepare_audio(pcm, chunk["text"])
                )
                emit("audio", index, len(chunks))
            except Exception as exc:
                raise RuntimeError(f"Integrated audio failed in chunk {key}: {exc}") from exc

        emit("language")
        engine.start_drafts()
        emit("draft")
        for index, chunk in enumerate(chunks, start=1):
            key = chunk["id"]
            try:
                data = load_features(folder / f"audio-{index}.npz", chunk["text"])

                def capture(data, index=index):
                    save_signal(folder / f"signal-{index - 1}.npz", data)

                results[key] = engine.draft(data, capture=capture)
                del data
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
