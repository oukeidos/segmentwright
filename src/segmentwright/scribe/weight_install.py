"""Share pinned model files independently of Python runtimes."""

import errno
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import model_source as source
from ..model_download import locked_file
from ..models import cached_ms_vad, local_audio_source
from ..shared_weights import link_or_copy, publish, publish_ms, verify
from .local.runtime import MODELS, digest


def install_file(repo: str, revision: str, name: str, destination: Path, sha256: str) -> None:
    """Install one pinned file in the inactive worker directory."""
    if source.model_source() == "modelscope":
        source.fetch_ms(repo, revision, name, destination, sha256)
        return
    from huggingface_hub import hf_hub_download

    cached = Path(hf_hub_download(repo, name, revision=revision))
    if digest(cached) != sha256:
        raise RuntimeError(f"Weight integrity check failed for {repo}/{name}")
    shutil.copy2(cached, destination)


def install_vad(directory: Path, hashes: dict[str, str]) -> None:
    directory.mkdir()
    if source.model_source() == "modelscope":
        cache = cached_ms_vad(hashes)
        for name in hashes:
            shutil.copy2(cache / name, directory / name)
        return
    repo, revision = MODELS["vad"]
    for name, sha256 in hashes.items():
        install_file(repo, revision, f"VAD/{name}", directory / name, sha256)


def install_weights(directory, group, hashes, repo, revision, *, local=None):
    if local:
        provided = Path(local).expanduser()
        verify(provided, hashes)
        cache = publish(group, hashes, provided.joinpath)
    elif source.model_source() == "modelscope":
        cache = publish_ms(group, hashes, repo, revision, snapshot=local_audio_source(group))
    else:
        from huggingface_hub import hf_hub_download

        cache = publish(
            group, hashes, lambda name: Path(hf_hub_download(repo, name, revision=revision))
        )
    for name in hashes:
        link_or_copy(cache / name, directory / name)


def share_active(preset, *, device=None):
    """Adopt a verified active installation without rerunning ASR or changing its identity."""
    if preset == "cohere":
        from .cohere import runtime

        group, hashes = "cohere", runtime.MODEL["sha256"]
    elif preset == "haas-ja":
        from .haas import runtime

        group, hashes = "nemotron", runtime.DIAR_FILES
    else:
        raise ValueError("segmentwright models asr share supports cohere and haas-ja")

    with locked_file(runtime.root() / "install.lock"):
        active = runtime.load_installation(device=device) if device else runtime.load_installation()
        directory = (
            active / "model"
            if preset == "cohere"
            else Path(active["directory"]) / "models/diarization"
        )
        verify(directory, hashes)
        cache = publish(group, hashes, directory.joinpath)
        linked = 0
        for name in hashes:
            src, dest = cache / name, directory / name
            if not src.samefile(dest):
                # Replace only equal, verified bytes. Never truncate an active file.
                with TemporaryDirectory(dir=dest.parent) as tmp:
                    staged = Path(tmp) / "weight"
                    try:
                        os.link(src, staged)
                    except OSError as exc:
                        if exc.errno in {errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EMLINK}:
                            continue
                        raise
                    staged.replace(dest)
            linked += 1
        verify(directory, hashes)
        return dict(preset=preset, cache=str(cache), linked=linked, total=len(hashes))
