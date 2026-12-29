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
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..file_output import publish
from ..subtitle_spec import Layout, resolve_spec
from ..worker_progress import Receiver, forward
from . import LAYOUTS as LAYOUTS
from . import audio, text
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


def _limits(root: Path, texts: dict[str, str]) -> dict[str, list[int]]:
    limits = {}
    for key, raw in texts.items():
        path = root / "acoustic-state" / key / "meta.json.gz"
        with gzip.open(path, "rb") as stream:
            table = json.load(stream)["table"]
        if hashlib.sha256(raw.encode()).hexdigest() != table["text"]:
            raise RuntimeError("Acoustic timeline does not match transcript")
        limits[key] = sorted({0, len(raw), *map(int, table["turn"]), *table["split"]})
    return limits


def _executor(root: Path, log, log_path: Path, paths: dict[str, str]):
    device = paths.get("device", "cpu")
    batch = paths.get("batch_size", "")
    env = os.environ.copy()
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN"):
        env.pop(name, None)
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TMPDIR=str(root),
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
            paths.get("cohere_host", ""),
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
            error = root / "errors" / f"{key}.json"
            if error.is_file():
                detail = json.loads(error.read_bytes())["message"]
                raise ValueError(f"Chunk {key} cannot fit the requested subtitle layout. {detail}")
            raise RuntimeError(
                f"Speech editor {stage} failed for chunk {key or 'batch'}. See {log_path}"
            )

    return execute


def _result(root, key, request, lang, spec, log):
    data = json.loads((root / "result" / f"{key}.json").read_bytes())
    pred = prediction(request, lang, data, spec=spec)
    if relaxation := pred.get("reading_time_relaxation"):
        log.write(json.dumps({"chunk": key, **relaxation}).encode() + b"\n")
    if losses := pred.get("reading_shortfalls_ms"):
        log.write(json.dumps({"chunk": key, "reading_shortfalls_ms": losses}).encode() + b"\n")
    return pred


@contextmanager
def _render_log(path: Path, *, overwrite: bool):
    # Keep the live log available on failure without truncating another file via a link.
    with TemporaryDirectory(prefix=".segmentwright-", dir=path.parent) as tmp:
        staged = Path(tmp) / "log"
        with staged.open("xb") as log:
            publish(staged, path, overwrite=overwrite)
            yield log


def render_saved(root, requests, lang, spec, log_path, progress, *, overwrite=False):
    """Render directly from speech decisions, without starting model workers."""
    with (
        _render_log(log_path, overwrite=overwrite) as log,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        execute = _executor(root, log, log_path, {})
        jobs = {
            pool.submit(execute, "syntax", key): (key, request) for key, request in requests.items()
        }
        result = {}
        for job in as_completed(jobs):
            job.result()
            key, request = jobs[job]
            result[key] = _result(root, key, request, lang, spec, log)
            progress(len(result))
        return result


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
        execute = _executor(root, log, log_path, paths)
        spec = Layout(**json.loads(paths["layout"])) if "layout" in paths else resolve_spec(lang)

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
                    if k not in ("language", "device", "batch_size", "layout", "save_analysis")
                },
            )
        except RuntimeError as exc:
            audio_log = root / "raw/front/audio.log"
            if audio_log.exists():
                with audio_log.open("rb") as source:
                    shutil.copyfileobj(source, log)
            raise RuntimeError(f"Speech analysis failed. See {log_path}") from exc
        with phase(status, "horizon"):
            for key, scores in text.punctuation(texts, lang, device=device).items():
                _write(root / "scores/input" / f"{key}.json", scores)
        with phase(status, "observe") as receive:
            execute("observe", receive=receive)

        # Keep memory bounded when processing a feature-length source.
        with ThreadPoolExecutor(max_workers=min(3, len(texts))) as pool:
            with phase(status, "layout") as receive:

                def stage(name: str) -> None:
                    jobs = [pool.submit(execute, name, key) for key in texts]
                    for done, job in enumerate(as_completed(jobs), 1):
                        job.result()
                        if receive:
                            receive(name, done, len(texts))

                # No display override is visible to ASR, audio or speaker search.
                stage("acoustics")
                _write(
                    root / "chunks.json",
                    dict(language=lang, keys=list(texts), layout=spec._asdict()),
                )
                stage("display")
                limits = _limits(root, texts)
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
                    pred = _result(root, key, request, lang, spec, log)
                    if paths.get("save_analysis"):
                        from .analysis_store import capture

                        pred["_analysis"] = capture(root, key, request)
                    result[request["id"]] = pred
                    progress(len(result))
                # Report jobs in completion order but deliver subtitles in source order.
                return {item["id"]: result[item["id"]] for item in requests}
