"""Publish complete job results without overwriting a concurrent writer."""

import stat
from pathlib import Path
from tempfile import TemporaryDirectory


def publish(staged: Path, destination: Path, *, overwrite: bool) -> None:
    """The caller stages on the destination filesystem and cleans up the staging path."""
    if overwrite:
        try:
            previous = destination.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(previous.st_mode):
                raise ValueError(f"Expected a regular output file: {destination}")
            # Replacing an inode must not make a private transcript more widely readable.
            staged.chmod(staged.stat().st_mode & previous.st_mode & 0o666)
        staged.replace(destination)
        return
    # link(2) creates the destination only if absent, in the same operation.
    # The staging directory is removed after publication, leaving just one name.
    try:
        destination.hardlink_to(staged)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output already exists. Choose a new filename or pass --overwrite: {destination}"
        ) from exc


def write_text(destination: Path, text: str, *, overwrite: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".segmentwright-", dir=destination.parent) as folder:
        staged = Path(folder) / "result"
        staged.write_text(text, encoding="utf-8")
        publish(staged, destination, overwrite=overwrite)
