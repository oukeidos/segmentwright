"""Orchestrate one source. All model and solver intermediates are job-local."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from ..worker_progress import Receiver, forward
from . import LAYOUTS, audio, text
from .progress import IntegratedProgress, phase
from .runtime import prediction


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _inputs(root: Path, source: Path, requests: list[dict], language: str) -> dict[str, str]:
    """Take exact slices from the normalized file, independent of packet cuts."""
    front = root / "raw/front"
    parts = {}
    texts = {}
    with wave.open(str(source), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz signed PCM16 audio")
        for index, request in enumerate(requests, 1):
            key = str(index)
            length, offset = request["duration_ms"], request["offset_ms"]
            raw = request["text"]
            if not raw.strip() or length < 500:
                raise ValueError(f"Insufficient time or empty transcript for {request['id']}")
            stream.setpos(offset * 16)
            data = stream.readframes(length * 16)
            if len(data) != length * 32:
                raise ValueError(f"Chunk outside normalized audio for {request['id']}")
            sha = hashlib.sha256(data).hexdigest()
            parts[key] = {
                "language": language,
                "ms": length,
                "offset": offset,
                "pcm": sha,
                "work": key,
                "vad": request["vad_ms"],
            }
            path = front / "speech" / key / "voice.wav"
            path.parent.mkdir(parents=True)
            with wave.open(str(path), "wb") as target:
                target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                target.writeframes(data)
            _write(front / "preset" / f"{key}.json", {"text": raw, "texts": [raw], "pcm": sha})
            texts[key] = raw
    _write(front / "parts.json", parts)
    _write(root / "chunks.json", {"language": language, "keys": list(texts)})
    return texts


def _limits(root: Path, texts: dict[str, str], width: int) -> dict[str, list[int]]:
    limits = {}
    for key, raw in texts.items():
        path = root / "layout/result" / f"{width}x2/sound/03" / key / "3.json.gz"
        with gzip.open(path, "rb") as stream:
            table = json.load(stream)["table"]
        if hashlib.sha256(raw.encode()).hexdigest() != table["text"]:
            raise RuntimeError("Acoustic timeline does not match transcript")
        limits[key] = sorted({0, len(raw), *map(int, table["turn"]), *table["split"]})
    return limits


def run(
    paths: dict[str, str], requests: list[dict], log_path: Path, progress: Callable[[int], None]
) -> dict:
    """Release each GPU worker before starting the next. Isolate mutable search state."""
    lang = paths["language"]
    device = paths["device"]
    batch = paths["batch_size"]
    status = progress if isinstance(progress, IntegratedProgress) else None
    with TemporaryDirectory(prefix="speech-syntax-") as tmp, log_path.open("ab") as log:
        root = Path(tmp).resolve()
        texts = _inputs(root, Path(paths["audio"]), requests, lang)
        env = os.environ.copy()
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN"):
            env.pop(name, None)
        env.update(
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TMPDIR=tmp,
            PYTHONHASHSEED="0",
        )

        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""

        def execute(stage: str, key: str = "", *, receive: Receiver | None = None) -> None:
            args = [
                sys.executable,
                "-B",
                "-m",
                "segmentwright.speech_syntax.worker",
                stage,
                paths["cohere_host"],
                key,
            ]
            worker_env = env
            if stage == "observe":
                args.extend((device, batch))
                if device == "cpu":
                    worker_env = dict(env, OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "4"))
            log.write(f"Starting {stage} {key}\n".encode())
            log.flush()
            with forward(worker_env, receive) as fds:
                result = subprocess.run(
                    args,
                    cwd=root,
                    env=worker_env,
                    pass_fds=fds,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(
                    f"Speech editor {stage} failed for chunk {key or 'batch'}. See {log_path}"
                )

        try:
            audio.prepare(
                root / "raw/front",
                lang,
                device=device,
                batch_size=int(batch) if batch else None,
                progress=status,
                paths={
                    k: Path(v)
                    for k, v in paths.items()
                    if k not in ("language", "device", "batch_size")
                },
            )
        except RuntimeError as exc:
            audio_log = root / "raw/front/audio.log"
            if audio_log.exists():
                with audio_log.open("rb") as source:
                    shutil.copyfileobj(source, log)
            raise RuntimeError(f"Speech analysis failed. See {log_path}") from exc
        with phase(status, "kaname"):
            for key, scores in text.punctuation(texts, lang, device=device).items():
                _write(root / "scores/input" / f"{key}.json", scores)
        with phase(status, "observe") as receive:
            execute("observe", receive=receive)

        # Keep memory bounded when processing a feature-length source.
        with ThreadPoolExecutor(max_workers=min(3, len(texts))) as pool:
            with phase(status, "layout") as receive:
                counts = {"acoustics": 0, "display": 0}
                lock = Lock()

                def layout(key: str) -> None:
                    for stage in ("acoustics", "display"):
                        execute(stage, key)
                        if receive:
                            with lock:
                                counts[stage] += 1
                                receive(stage, counts[stage], len(texts))

                list(pool.map(layout, texts))
                limits = _limits(root, texts, LAYOUTS[lang][0])
            with phase(status, "udmono"):
                for key, words in text.dependencies(texts, limits, lang, device=device).items():
                    _write(root / "tokens" / f"{key}.json", words)
            with phase(status, "syntax"):
                jobs = {
                    pool.submit(execute, "syntax", key): (key, request)
                    for key, request in zip(texts, requests, strict=True)
                }
                result = {}
                for job in as_completed(jobs):
                    job.result()
                    key, request = jobs[job]
                    data = json.loads((root / "result" / f"{key}.json").read_bytes())
                    result[request["id"]] = prediction(request, lang, data)
                    if relaxation := result[request["id"]].get("reading_time_relaxation"):
                        log.write(json.dumps({"chunk": key, **relaxation}).encode() + b"\n")
                    progress(len(result))
                # Report jobs in completion order but deliver subtitles in source order.
                return {item["id"]: result[item["id"]] for item in requests}
