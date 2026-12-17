import pytest


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """CLI tests must not read the developer's API key or segmentation preferences."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for language in ("JA", "EN"):
        monkeypatch.delenv(f"SEGMENTWRIGHT_{language}_SEGMENTATION", raising=False)
