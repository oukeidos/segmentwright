"""Runs only inside the pinned Haas environment; never imports product ML modules."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from contract import MAX_SAMPLES, SAMPLE_RATE, validate_bounds  # noqa: E402


def transcribe(model, parts, batch, decode):
    """Observe NeMo's own batches without splitting or rerunning its decoder."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from worker_progress import emit
    finally:
        sys.path.pop(0)

    original = model.transcribe_generator
    total = len(parts)

    def observe(*args, **kwargs):
        completed = 0
        iterator = original(*args, **kwargs)
        while True:
            if completed < total:
                end = min(completed + batch, total)
                emit("batch" if end > completed + 1 else "start", end, total)
            try:
                result = next(iterator)
            except StopIteration:
                return
            yield result
            # The pinned no-vocabulary path returns one hypothesis per input.
            for _ in result:
                completed += 1
                emit("decoded", completed, total)

    model.transcribe_generator = observe
    try:
        return decode(model, parts, batch_size=batch)
    finally:
        model.transcribe_generator = original


def run(job):
    import haas_asr
    import numpy as np
    import soundfile as sf
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Haas requires an NVIDIA CUDA GPU supporting bfloat16")
    batch = job.get("batch_size", 4)
    if type(batch) is not int or batch < 1:
        raise ValueError("Haas batch_size must be a positive integer")
    if job.get("probe"):
        audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
        bounds = [[0, len(audio)]]
    else:
        audio, sr = sf.read(job["audio"], dtype="float32")
        if sr != SAMPLE_RATE or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("Haas requires finite mono 16kHz audio")
        bounds = job["bounds"]
    validate_bounds(bounds, len(audio))
    parts = [audio[a:b] for a, b in bounds]
    if any(len(part) > MAX_SAMPLES for part in parts):
        raise ValueError("Haas model input exceeds 29.5 seconds")
    start = time.perf_counter()
    model = haas_asr.load_model(job["model_path"])
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        if job.get("probe"):
            texts = haas_asr.transcribe(model, parts, batch_size=batch)
        else:
            texts = transcribe(model, parts, batch, haas_asr.transcribe)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "Haas CUDA out of memory; retry explicitly with --haas-batch-size 1"
        ) from exc
    if len(texts) != len(bounds) or any(not isinstance(t, str) for t in texts):
        raise ValueError("Invalid Haas result count or text")
    return {
        "texts": texts,
        "batch_size": batch,
        "precision": "bfloat16",
        "model_load_seconds": load_seconds,
        "inference_seconds": time.perf_counter() - start,
        "inference_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "inference_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "empty_chunks": [i + 1 for i, text in enumerate(texts) if not text.strip()],
    }


if __name__ == "__main__":
    if sys.argv[1] == "--probe":
        request = {"probe": True, "model_path": sys.argv[2], "batch_size": 1}
        destination = Path(sys.argv[3])
    else:
        request = json.loads(Path(sys.argv[1]).read_text())
        destination = Path(sys.argv[2])
    destination.write_text(json.dumps(run(request), ensure_ascii=False, indent=2) + "\n")
