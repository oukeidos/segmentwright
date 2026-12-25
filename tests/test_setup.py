"""The public setup path is exercised without any installed weights or credentials."""

import subprocess
import sys
from pathlib import Path

import pytest

from segmentwright import cli, setup
from segmentwright.languages import CODES
from segmentwright.models import catalog
from segmentwright.scribe.cohere import runtime as cohere
from segmentwright.speech_syntax import text, text_models


def test_bootstrap_requires_only_python_before_install(tmp_path):
    src = Path(setup.__file__).parents[1]
    run = subprocess.run(
        [
            sys.executable,
            "-ISB",
            "-c",
            "import sys;sys.path.insert(0,sys.argv[1]);from segmentwright.setup import bootstrap;"
            "assert bootstrap(None, ['--dry-run']) == 0",
            str(src),
        ],
        env={"HOME": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert not run.returncode, run.stderr
    assert "11.20 GB" in run.stdout and "cohere" in run.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_installer_uses_selected_backend_only(tmp_path, monkeypatch, device):
    calls = []
    monkeypatch.setattr(setup, "_system", lambda: None)
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, **opts: calls.append(cmd))
    setup._base(tmp_path, device)
    if device == "cpu":
        assert not any(cmd[:2] == ["uv", "sync"] for cmd in calls)
        assert "--require-hashes" in calls[1]
        assert calls[1][calls[1].index("--torch-backend") + 1] == "cpu"
        assert calls[2][-1] == ".[speech]"
    else:
        assert calls[0][:5] == ["uv", "sync", "--locked", "--extra", "speech"]
        assert "--inexact" in calls[0]


def test_invalid_existing_environment_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_system", lambda: None)
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "marker").write_text("old")
    with pytest.raises(RuntimeError, match="fresh checkout"):
        setup._base(tmp_path, "cuda")
    assert (venv / "marker").read_text() == "old"


def test_default_public_plan_avoids_classic():
    plan, _ = setup.parse("setup", [])
    assert plan.device == "cuda" and plan.languages == CODES and len(plan.languages) == 10
    assert plan.asr == ("cohere",)
    assert plan.runtimes == ("audio", "moss", "udmono")
    assert not plan.github and not plan.source
    assert "kanaria" not in str(setup._steps(plan, True))


def test_cli_dry_run_offline_and_no_installs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(setup, "_steps", lambda *a: pytest.fail("dry run must have no effects"))
    assert (
        cli.main(["setup", "--language", "ko", "--language", "ko", "--device", "cpu", "--dry-run"])
        == 0
    )
    out = capsys.readouterr().out
    assert "Languages: ko\n" in out and "cpu" in out
    assert "ja-integrated" not in out
    assert not list(tmp_path.iterdir())


def test_doctor_verifies_exact_subset(monkeypatch):
    monkeypatch.setattr(catalog, "installed_languages", lambda: ("de", "fr"))
    plan, _ = setup.parse("doctor", [])
    assert plan.languages == ("de", "fr")
    assert setup.parse("doctor", ["--all"])[0].languages == CODES
    assert setup.parse("doctor", ["--language", "it"])[0].languages == ("it",)
    calls = []
    monkeypatch.setattr(text_models, "install", lambda _, **kw: calls.append(kw))
    monkeypatch.setattr(text, "preflight", lambda *a, **kw: None)
    setup._text(plan, False)
    assert calls == [{"languages": ("de", "fr"), "verify_only": True}]


def test_component_selection():
    for asr in setup.LOCAL_PRESETS:
        plan, _ = setup.parse("setup", ["--asr", asr])
        assert plan.asr == (asr,) and plan.editor is None and not plan.runtimes
        combined, _ = setup.parse("install", ["--asr", asr])
        assert combined.editor == "speech-syntax"
        assert combined.asr.count("cohere") == 1
    classic, _ = setup.parse("setup", ["--segmentation", "ja-classic", "--github"])
    assert classic.github and classic.languages == ("ja",)
    assert classic.asr == ("kanaria",) and "ginza" in classic.runtimes
    lines, _ = setup.parse(
        "setup", ["--segmentation", "keep-lines", "--asr", "kanaria", "--device", "cpu"]
    )
    assert lines.runtimes == ("cohere",) and lines.asr == ("kanaria",)
    assert setup.parse("setup", ["--segmentation", "llm", "--alignment-model", "nemotron"])[
        0
    ].runtimes == ("nemotron",)


@pytest.mark.parametrize(
    "args",
    [
        "--language ja --all",
        "--asr granite --device cpu",
        "--github",
        "--source x",
        "--segmentation ja-classic --language zh",
        "--segmentation ja-classic --device cpu",
        "--asr kanaria --language ko",
        "--alignment-model cohere",
        "--segmentation keep-lines --alignment-model parakeet --language nl",
    ],
)
def test_invalid_combinations_fail_before_any_install(args):
    with pytest.raises(SystemExit):
        setup.parse("setup", args.split())


def test_failed_worker_check_does_not_trigger_reinstallation(tmp_path, monkeypatch):
    monkeypatch.setattr(cohere, "root", lambda: tmp_path)
    monkeypatch.setattr(cohere, "install", lambda **kwargs: pytest.fail("unexpected install"))
    (tmp_path / "active.json").write_text('{"id":"missing","profile":"invalid"}')
    with pytest.raises(RuntimeError, match="outdated"):
        setup._worker("cohere", "cuda", True)
    with pytest.raises(RuntimeError, match="outdated"):
        setup._worker("cohere", "cpu", True)


def test_cohere_only_created_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cohere, "root", lambda: tmp_path)
    actions = []
    monkeypatch.setattr(cohere, "install", lambda device: actions.append(("install", device)))
    monkeypatch.setattr(cohere, "doctor", lambda device: actions.append(("doctor", device)))
    setup._worker("cohere", "cpu", False)
    setup._worker("cohere", "cpu", True)
    (tmp_path / "active-cpu.json").touch()
    setup._worker("cohere", "cpu", True)
    assert actions == [("doctor", "cpu"), ("install", "cpu"), ("doctor", "cpu")]


def test_step_failure_stops_and_suggests_correct_repair(monkeypatch, capsys):
    def fail():
        raise RuntimeError("broken library")

    monkeypatch.setattr(setup, "_steps", lambda *a: [("Audio", fail), ("Later", pytest.fail)])
    assert cli.main(["doctor", "--device", "cpu", "--language", "de"]) == 1
    message = capsys.readouterr().err
    assert "Audio failed: broken library" in message
    assert "segmentwright setup --device cpu --language de" in message
