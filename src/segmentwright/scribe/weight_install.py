"""Share only pinned Cohere and Nemotron diarization files, never Python runtimes."""

import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..model_download import locked_file
from ..shared_weights import link_or_copy, publish, verify


def install_weights(directory, group, hashes, repo, revision, *, local=None):
    from huggingface_hub import hf_hub_download

    def fetch(name):
        if local:
            return Path(local).expanduser() / name
        return Path(hf_hub_download(repo, name, revision=revision))

    if local:
        verify(Path(local).expanduser(), hashes)
    cache = publish(group, hashes, fetch)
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
