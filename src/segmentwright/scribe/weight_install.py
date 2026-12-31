"""Share pinned model files independently of Python runtimes."""

import errno
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import model_source as source
from ..model_download import locked_file
from ..models import cached_ms_vad, local_audio_source
from ..models.pins import SOURCES
from ..shared_weights import link_or_copy, publish, publish_ms, verify
from .local.runtime import digest


def install_vad(directory: Path, hashes: dict[str, str]) -> None:
    directory.mkdir()
    if source.model_source() == "modelscope":
        cache = cached_ms_vad(hashes)
        for name in hashes:
            shutil.copy2(cache / name, directory / name)
        return
    from huggingface_hub import hf_hub_download

    repo, revision = SOURCES["vad"]
    for name, sha256 in hashes.items():
        cached = Path(hf_hub_download(repo, f"VAD/{name}", revision=revision))
        if digest(cached) != sha256:
            raise RuntimeError(f"Weight integrity check failed for {repo}/VAD/{name}")
        shutil.copy2(cached, directory / name)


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
    if preset != "cohere":
        raise ValueError("segmentwright models asr share supports only cohere")

    from .cohere import runtime

    hashes = runtime.MODEL["sha256"]
    with locked_file(runtime.root() / "install.lock"):
        active = runtime.load_installation(device=device) if device else runtime.load_installation()
        directory = active / "model"
        verify(directory, hashes)
        cache = publish("cohere", hashes, directory.joinpath)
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
