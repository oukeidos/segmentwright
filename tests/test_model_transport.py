"""ModelScope transport tests without network access or real model files."""

import hashlib
import io
import urllib.error
import urllib.request
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from segmentwright import model_source as hub

REVISION = "a" * 40
BODY = b"abcdefgh"
SHA = hashlib.sha256(BODY).hexdigest()


def response(data=BODY, *, status=200, **headers):
    stream = io.BytesIO(data)
    stream.status = status
    stream.headers = headers
    return stream


@pytest.fixture
def transport(tmp_path, monkeypatch):
    request = Mock()
    monkeypatch.setattr(hub.urllib.request, "build_opener", lambda *args: Mock(open=request))
    monkeypatch.setattr(hub.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("HF_TOKEN", "unused")
    return tmp_path / "weights", request


def fetch(path, **kwargs):
    return hub.download_ms("Example/Model", REVISION, "dir/one + two", path, SHA, **kwargs)


def test_public_pinned_download_then_offline_reuse(transport):
    path, request = transport
    request.return_value = response()
    assert fetch(path, size=len(BODY)).read_bytes() == BODY
    assert fetch(path) == path
    request.assert_called_once()
    req = request.call_args.args[0]
    url = urlsplit(req.full_url)
    assert url.scheme == "https" and url.netloc == "modelscope.cn"
    assert url.path == "/api/v1/models/Example/Model/repo"
    assert parse_qs(url.query) == {"Revision": [REVISION], "FilePath": ["dir/one + two"]}
    assert not req.has_header("Authorization")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(path)
    assert path.read_bytes() == b"bad"
    request.assert_called_once()


def test_unknown_revision_never_contacts_a_host(transport):
    path, request = transport
    with pytest.raises(ValueError, match="No verified"):
        hub.fetch_ms("Example/Model", REVISION, "file", path, SHA)
    with pytest.raises(ValueError, match="pinned"):
        hub.download_ms("Example/Model", "main", "file", path, SHA)
    request.assert_not_called()


@pytest.mark.parametrize("resume", [False, True])
def test_interrupted_body_uses_range_or_restarts(transport, resume):
    path, request = transport
    first = response(BODY[:3], **{"Content-Length": str(len(BODY))})
    partial = response(BODY[3:], status=206, **{"Content-Range": "bytes 3-7/8"})
    request.side_effect = [first, partial if resume else response()]
    assert fetch(path).read_bytes() == BODY
    assert request.call_args.args[0].get_header("Range") == "bytes=3-"


def test_reject_wrong_resume_offset_and_remove_temporary_file(transport):
    path, request = transport
    request.side_effect = [
        response(BODY[:3]),
        response(BODY[3:], status=206, **{"Content-Range": "bytes 2-6/8"}),
    ]
    with pytest.raises(RuntimeError, match="range"):
        fetch(path, size=len(BODY))
    assert not list(path.parent.iterdir())


@pytest.mark.parametrize("size", [None, 1])
def test_corrupt_or_oversized_file_is_never_published(transport, size):
    path, request = transport
    request.return_value = response(b"bad file")
    with pytest.raises(ValueError, match="SHA-256|size"):
        fetch(path, size=size)
    assert not list(path.parent.iterdir())


@pytest.mark.parametrize("code,attempts", [(404, 1), (503, 3)])
def test_http_error_without_signed_url_or_fallback(transport, code, attempts):
    path, request = transport
    request.side_effect = urllib.error.HTTPError(
        "https://cdn.modelscope.cn/?secret", code, "secret", {}, None
    )
    with pytest.raises(RuntimeError, match=f"ModelScope HTTP {code}") as exc:
        fetch(path)
    assert "secret" not in str(exc.value)
    assert request.call_count == attempts
    assert not list(path.parent.iterdir())


def test_concurrent_publication_cannot_overwrite_existing_bytes(transport):
    path, request = transport

    def concurrent(*args, **kwargs):
        path.write_bytes(b"other")
        return response()

    request.side_effect = concurrent
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(path)
    assert path.read_bytes() == b"other"


def test_cancel_discards_staged_file(transport):
    path, request = transport
    request.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        fetch(path)
    assert not list(path.parent.iterdir())


def test_redirects_only_to_https_modelscope():
    handler = hub._ModelScopeRedirect()
    req = urllib.request.Request("https://modelscope.cn/api/example")

    def redirect(url):
        return handler.redirect_request(req, None, 302, "", {}, url)

    assert redirect("https://cdn-lfs-cn-1.modelscope.cn/file").host == "cdn-lfs-cn-1.modelscope.cn"
    for url in (
        "http://modelscope.cn/",
        "https://notmodelscope.cn/",
        "https://modelscope.cn.example.org/",
        "https://user@modelscope.cn/",
        "https://modelscope.cn:8080/",
    ):
        with pytest.raises(RuntimeError, match="redirect"):
            redirect(url)
