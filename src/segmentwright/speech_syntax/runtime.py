"""Bridge the subtitle pipeline to the speech and syntax editor."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..subtitle_spec import Layout, resolve_spec
from . import LAYOUTS, audio, text, text_models
from .progress import IntegratedProgress as IntegratedProgress
from .reading import validate_adjustments

if TYPE_CHECKING:
    from ..config import AppConfig


def engine_info() -> dict:
    return {
        "model": "speech-syntax",
        "version": "2",
        "text_models": dict(text_models.REVISIONS),
    }


def check_layout_runtime() -> None:
    """The CPU layout workers run without any of the inference runtimes."""
    for name in ("numba", "regex", "scipy"):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"Speech layout requires {name}. Install the speech extra.")


def runtime_paths(
    config: AppConfig, *, detail: Callable[[str], None] | None = None
) -> dict[str, str]:
    """Check all local runtimes before transcription. The pipeline adds the WAV path."""
    if config.language not in LAYOUTS:
        raise ValueError(f"Unsupported speech language: {config.language}")
    check_layout_runtime()
    device = "cuda" if config.device == "auto" else config.device
    if detail:
        detail(f"Checking Cohere runtime ({device})...")
    from ..scribe.cohere.runtime import load_installation

    host = load_installation(device=device)
    if detail:
        detail("Checking audio models and libraries...")
    models = audio.runtime_paths(config.firered_vad_model_dir)
    text.preflight(config.language, device=device, detail=detail)
    return {
        "language": config.language,
        "device": device,
        "batch_size": str(config.speech_batch_size or ""),
        "cohere_host": str(host),
        **{name: str(path) for name, path in models.items()},
    }


def run_worker(
    paths: dict[str, str],
    requests: list[dict],
    log_path: Path,
    progress: Callable[[int], None],
) -> dict:
    if not requests:
        return {}
    if len({item["source"] for item in requests}) != 1:
        raise ValueError("Speech segmentation requires a single source")
    identifiers = {item["id"] for item in requests}
    if len(identifiers) != len(requests):
        raise ValueError("Duplicate speech chunk identifier")
    if not Path(paths["audio"]).is_absolute():
        raise ValueError("Expected an absolute normalized WAV path")
    from .runner import run

    log_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = run(paths, requests, log_path, progress)
    if predictions.keys() != identifiers:
        raise ValueError("Speech editor returned different chunk identifiers")
    return predictions


def prediction(request: dict, language: str, data: dict, *, spec: Layout | None = None) -> dict:
    """Validate a complete relative timeline. Keep dialogue prefixes display-only."""
    from ._solver.unicode import units

    if language not in LAYOUTS:
        raise ValueError(f"Unsupported speech language: {language}")
    layout = spec or resolve_spec(language)
    width, standard = layout.standard, layout.ms_per_char
    ms_per_character = data.get("ms_per_character", standard)
    if type(ms_per_character) is not int or not 0 < ms_per_character <= standard:
        raise ValueError("Invalid speech reading time")
    if layout.strict_cps and ms_per_character != standard:
        raise ValueError("Strict CPS cannot be relaxed")
    source = request["text"]
    limit = request["duration_ms"]
    if type(limit) is not int or limit <= 0 or not source.strip():
        raise ValueError("Expected a nonempty timed transcript")
    boundaries = {end for _, end in units(source)}
    turns = set(data["turn"])
    required = turns.union(data["split"])
    if any(type(i) is not int or not 0 < i < len(source) for i in required):
        raise ValueError("Invalid speech boundary")
    cuts, wraps, clock, cues = [], [], [], []
    position = previous_end = 0
    rows = data["t"]
    losses = data.get("reading_shortfalls_ms", [0] * len(rows))
    if type(losses) is not list or any(type(t) is not int for t in losses):
        raise ValueError("Invalid speech reading time adjustments")
    for row, loss in zip(rows, losses, strict=True):
        if len(row) != 5 or any(type(value) is not int for value in row):
            raise ValueError("Expected five integers in a speech editor row")
        i, j, start, end, p = row
        if (
            i != position
            or not i < j <= len(source)
            or j not in boundaries
            or (p and (layout.max_lines == 1 or not i < p < j or p not in boundaries))
        ):
            raise ValueError(f"Invalid speech cue range at character {position}")
        minimum = max(layout.min_ms, (j - i) * ms_per_character - loss)
        if start < previous_end or end > limit or not minimum <= end - start <= layout.max_ms:
            raise ValueError(f"Invalid speech cue timing at character {i}")

        lines = [source[i:p], source[p:j]] if p else [source[i:j]]
        marked = p in turns
        for line in lines:
            display = "- " + line if marked and not line.startswith("- ") else line
            if not line.strip() or len(display) > width or "\n" in line or "\r" in line:
                raise ValueError(f"Invalid speech cue line at character {i}")
        if p:
            wraps.append(p)
        cuts.append(j)
        clock.append([i, j, p, start, end])
        cues.append(
            dict(
                i=i,
                j=j,
                p=p,
                start_ms=start,
                end_ms=end,
                lines=lines,
                display_marker=marked,
                speaker_count=2 if marked else None,
                needs_review=False if marked else None,
                best_guess=None,
                two_speaker_score=None,
            )
        )
        position, previous_end = j, end
    if position != len(source) or required.difference(cuts, wraps):
        raise ValueError("Speech cues must cover all text and preserve required boundaries")
    result = dict(cuts=cuts[:-1], lines=wraps, clock=clock, cues=cues, limit=limit)
    validate_adjustments(clock, losses, ms_per_character, layout)
    if any(losses):
        result["reading_shortfalls_ms"] = losses
    if ms_per_character < standard:
        result["reading_time_relaxation"] = {
            "standard_ms_per_character": standard,
            "applied_ms_per_character": ms_per_character,
        }
    return result
