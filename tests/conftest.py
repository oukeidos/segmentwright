import pytest


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """CLI tests must not read the developer's API key."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
