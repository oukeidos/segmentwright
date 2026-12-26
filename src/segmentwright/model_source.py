"""Select a public model host independently of package installation and cache identity."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile

_SOURCES = ("huggingface", "modelscope")
_OVERRIDE: ContextVar[str | None] = ContextVar("model_source", default=None)

# (upstream repository, revision) -> (ModelScope repository, revision).
# A new upstream revision must be checked before enabling its mirror.
# Cohere pins identical files at different revisions for transcription and editing.
_MIRRORS = {
    ("CohereLabs/cohere-transcribe-2.0", "8a0c7272cdf99168c6e10da85da28d532502f50c"): (
        "CohereLabs/cohere-transcribe-2.0",
        "9644b1e7cd530d3d2ea7b8093862041e599a8f29",
    ),
    ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"): (
        "CohereLabs/cohere-transcribe-2.0",
        "9644b1e7cd530d3d2ea7b8093862041e599a8f29",
    ),
    ("nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba"): (
        "nv-community/Nemotron-3-Diarization",
        "88dae52f580f13a98fd5cf7a833bde68b84bd7ea",
    ),
    ("FireRedTeam/FireRedVAD", "7990aaccc6b7aec1e527743bd30201f2c4a03b8c"): (
        "FireRedTeam/FireRedVAD",
        "7e8b908179326819d9605f9b94ca6e692e8f6790",
    ),
    ("OpenMOSS-Team/MOSS-Transcribe-Diarize", "10304d926740cf5a5cee05a268086e3265197910"): (
        "openmoss/MOSS-Transcribe-Diarize",
        "128f95f4ac16b0c4a1968888fc7770c4d12d62fb",
    ),
    ("Horizon-Labs/punctuation-restoration-small", "23399c0377ed6202a3b8a79265087db6f92bafc8"): (
        "paincupid/punctuation-restoration-small",
        "33e5a60d73b3dd7e50e766faa99688f55a6433d3",
    ),
    ("FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389"): (
        "FacebookAI/xlm-roberta-large",
        "4ab9e72513f2cd3168186aba25bf3d55162441b1",
    ),
    ("TurkuNLP/udmono-models", "36ee6c0db24cf3d17c5db7598bc071477fa2d610"): (
        "TurkuNLP/udmono-models",
        "217399ed0d533b89bebb8cd70ba849babfe52307",
    ),
    ("third-intelligence/Haas-ja-v1.0", "660728d39019e5e065046154beca44ac9a66a540"): (
        "third-intelligence/Haas-ja-v1.0",
        "54910b30b9ec170037d4f6b7e43a175074758c45",
    ),
}


def add_model_source(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-source",
        choices=_SOURCES,
        help="Public model downloads only (SEGMENTWRIGHT_MODEL_SOURCE, default: huggingface).",
    )


def model_source() -> str:
    source = _OVERRIDE.get()
    if source is None:
        source = os.getenv("SEGMENTWRIGHT_MODEL_SOURCE", "huggingface")
    if source not in _SOURCES:
        raise ValueError("SEGMENTWRIGHT_MODEL_SOURCE must be huggingface or modelscope")
    return source


@contextmanager
def using_model_source(value: str | None) -> Iterator[str]:
    token = _OVERRIDE.set(model_source() if value is None else value)
    try:
        yield model_source()
    finally:
        _OVERRIDE.reset(token)


def ms_repository(repo: str, revision: str) -> tuple[str, str]:
    try:
        return _MIRRORS[repo, revision]
    except KeyError:
        raise ValueError(f"No verified ModelScope source for {repo}@{revision}") from None


def fetch_ms(
    repo: str,
    revision: str,
    filename: str,
    destination: Path,
    sha256: str,
    *,
    size: int | None = None,
) -> Path:
    return download_ms(*ms_repository(repo, revision), filename, destination, sha256, size=size)


class _ModelScopeRedirect(urllib.request.HTTPRedirectHandler):
    """Keep anonymous requests on ModelScope, including its download CDN."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        host = url.hostname or ""
        if (
            url.scheme != "https"
            or not (host == "modelscope.cn" or host.endswith(".modelscope.cn"))
            or url.username is not None
            or url.port not in (None, 443)
        ):
            raise RuntimeError("Refused a redirect outside ModelScope")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _verify(path: Path, sha256: str, size: int | None) -> None:
    invalid = path.is_symlink() or not path.is_file()
    if invalid or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Invalid existing model file: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _receive(url: str, stream, label: str, size: int | None) -> str:
    opener = urllib.request.build_opener(_ModelScopeRedirect())
    digest = hashlib.sha256()
    for attempt in range(3):
        offset = stream.tell()
        headers = {"Accept-Encoding": "identity", "User-Agent": "Segmentwright"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if r.status == 206 and offset:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise RuntimeError(f"Invalid download range for {label}")
                elif r.status == 200:
                    if offset:
                        stream.seek(0)
                        stream.truncate()
                        digest = hashlib.sha256()
                else:
                    raise RuntimeError(f"Unexpected response HTTP {r.status} for {label}")
                length = r.headers.get("Content-Length")
                if size is None and length is not None:
                    size = stream.tell() + int(length)
                while data := r.read(1024 * 1024):
                    if size is not None and stream.tell() + len(data) > size:
                        raise ValueError(f"Unexpected size for {label}")
                    stream.write(data)
                    digest.update(data)
                if size is not None and stream.tell() < size:
                    raise http.client.IncompleteRead(b"")
                return digest.hexdigest()
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"ModelScope HTTP {exc.code} for {label}") from None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            ConnectionError,
            TimeoutError,
        ) as exc:
            if attempt == 2:
                # A CDN error can contain a signed URL. Log only the public file identity.
                raise RuntimeError(f"ModelScope {type(exc).__name__} for {label}") from None
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download_ms(
    repo: str,
    revision: str,
    filename: str,
    destination: Path,
    sha256: str,
    *,
    size: int | None = None,
) -> Path:
    """Fetch a fixed public file. Never publish partial bytes or overwrite a cache entry."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("ModelScope downloads require a pinned revision and SHA-256")
    if destination.exists() or destination.is_symlink():
        _verify(destination, sha256, size)
        return destination
    query = urllib.parse.urlencode({"Revision": revision, "FilePath": filename})
    url = f"https://modelscope.cn/api/v1/models/{repo}/repo?{query}"
    label = f"{repo}@{revision}/{filename}"
    print(f"  ModelScope: {repo}/{filename}", file=sys.stderr, flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as stage:
        if _receive(url, stage, label, size) != sha256:
            raise ValueError(f"SHA-256 mismatch for {label}")
        stage.close()
        try:
            os.link(stage.name, destination)
        except FileExistsError:
            _verify(destination, sha256, size)
    return destination
