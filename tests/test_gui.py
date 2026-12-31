"""The desktop front end shares the CLI contract and keeps Qt optional."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from segmentwright import cli
from segmentwright.gui.job import (
    FLAGS,
    MAX_WARNINGS,
    MODELS,
    OPENROUTER,
    TRANSCRIPT,
    Choices,
    Progress,
    available,
    destination,
)
from segmentwright.scribe import defaults
from segmentwright.scribe.presets import PRESETS

pytestmark = pytest.mark.usefixtures("isolated_settings")


def test_help_without_importing_qt():
    code = """
import sys
from segmentwright.cli import main
try:
    main(["gui", "--help"])
finally:
    assert "PySide6" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "segmentwright gui" in result.stdout


@pytest.mark.parametrize("mode", ["standard", "compact", "json"])
def test_desktop_options_match_cli(tmp_path, mode):
    media = tmp_path / "a & b.wav"
    media.touch()
    choices = Choices("ko", device="cpu", style=mode, markers=False)
    args = choices.arguments(media, destination(media, choices.suffix))
    config = cli.build_config(cli.build_parser().parse_args(args))
    assert config.input_path == media
    assert config.language == "ko"
    assert config.scribe.local and config.scribe.preset == "cohere"
    assert config.scribe.device == config.device == "cpu"
    assert not config.overwrite
    if mode == "json":
        assert config.output_path == tmp_path / "a & b.json"
        assert config.transcribe_only
        assert config.subtitle_style is None
        assert "--no-speaker-markers" not in args
    else:
        assert config.output_path == tmp_path / "a & b.srt"
        assert config.subtitle_style == mode
        assert not config.speaker_markers


def test_incompatible_sources_stay_unavailable():
    assert available("kanaria", "ja", "cpu")
    assert not available("kanaria", "en", "cpu")
    assert not available("missing", "en", "auto")
    with pytest.raises(ValueError, match="--device"):
        Choices("ja", model="kanaria", device="cuda").arguments(Path("in.wav"), Path("out.srt"))


def test_desktop_sources_and_temporary_files(tmp_path, capsys):
    assert (
        set(MODELS)
        == set(FLAGS["--asr"].choices)
        == {"cohere", "kanaria", "gemini", "openrouter", "astra", "mai-transcribe-2.5", "scribe-v2"}
    )
    with pytest.raises(SystemExit):
        cli.main(["--list-asr"])
    listing = capsys.readouterr().out
    assert "beta" not in listing.lower()
    assert {
        line.split()[0]
        for line in listing.splitlines()
        if line and not line.startswith((" ", "zh "))
    } == set(MODELS)
    excluded = {
        "--no-cache",
        "--cache-dir",
        "--artifacts",
        "--verbose",
        "--overwrite",
        "--openrouter-base-url",
        "--openrouter-api-key-env",
        "--force-gemini",
        "--firered-vad-model-dir",
        "--model-source",
        "--save-analysis",
    }
    for model in (*MODELS, TRANSCRIPT):
        for engine in FLAGS["--segmentation"].choices:
            pages = Choices("ja", model, options={"--segmentation": engine}).pages()
            assert not excluded.intersection(
                flag for page in pages.values() for group in page.values() for flag in group
            )
    job = Choices("en", options={"--verbose": True, "--artifacts": "unwanted", "--no-cache": True})
    args = job.arguments(tmp_path / "input.wav", tmp_path / "output.srt")
    assert not excluded.intersection(args)
    config = cli.build_config(cli.build_parser().parse_args(args))
    assert config.cache_enabled and config.cache_dir is None and not config.artifacts_explicit


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("style", ["standard", "json"])
def test_presets_only_send_applicable_settings(tmp_path, model, style):
    media = tmp_path / "clip.wav"
    media.touch()
    options = {
        "--cohere-batch-size": "2",
        "--gemini-model": "test-gemini",
        "--gemini-temperature": "0.5",
        "--openrouter-model": "test/custom",
        "--env-file": str(tmp_path / "key file"),
        "--max-lines": "1",
    }
    choices = Choices("ja", model, style=style, options=options)
    args = choices.validated_arguments(media, media.with_suffix(choices.suffix))
    config = cli.build_config(cli.build_parser().parse_args(args))
    assert ("--max-lines" in args) == (style == "standard")
    assert ("--env-file" in args) == (choices.provider != "Local")
    assert ("--cohere-batch-size" in args) == (model == "cohere")
    assert ("--gemini-model" in args) == (model == "gemini")
    assert ("--openrouter-model" in args) == (model == "openrouter")
    if model == "gemini":
        assert config.scribe is None
        assert config.gemini_model == choices.model_id == "test-gemini"
        assert config.gemini_temperature == 0.5
    else:
        expected = "test/custom" if model == "openrouter" else PRESETS[model].model
        assert config.scribe.model == choices.model_id == expected
        if model in OPENROUTER:
            assert config.scribe.openrouter_api_key_env == defaults.DEFAULT_OPENROUTER_API_KEY_ENV
            assert config.scribe.preset == (None if model == "openrouter" else model)


def test_import_and_resegmentation(tmp_path):
    media, transcript = tmp_path / "clip.wav", tmp_path / "clip.json"
    media.touch()
    transcript.touch()
    choices = Choices(
        "",
        TRANSCRIPT,
        markers=False,
        options={
            "--transcript": str(transcript),
            "--segmentation": "llm",
            "--no-resegmentation-preserve-line-breaks": True,
            "--repair": False,
            "--max-lines": "1",
        },
    )
    args = choices.validated_arguments(media, media.with_suffix(".srt"))
    assert not set(args).intersection(
        {"--asr", "--language", "--no-speaker-markers", "--max-lines"}
    )
    config = cli.build_config(cli.build_parser().parse_args(args))
    assert config.transcript_path == transcript and config.language is None
    assert not config.repair and not config.resegmentation_preserve_line_breaks


def test_output_avoids_files_and_dangling_links(tmp_path):
    media = tmp_path / "untitled.1.mov"
    (tmp_path / "untitled.1.srt").touch()
    (tmp_path / "untitled.1 (2).srt").symlink_to(tmp_path / "absent")
    assert destination(media, ".srt") == tmp_path / "untitled.1 (3).srt"


def test_fraction_is_not_carried_between_stages():
    p = Progress()
    p.read("[2] Transcribe... (cohere)")
    p.read("  Cohere: chunk 1/4 transcribed (elapsed)")
    assert p == Progress("Transcribe", 1, 4)
    p.read("  3/8 MOSS audio analysis...")
    assert p == Progress("MOSS audio analysis")
    p.read("  MOSS audio analysis: 2/4 chunks complete")
    p.read("  MOSS chunk 3/4, windows 1/2")
    p.read("  MOSS audio analysis: 5/4 chunks complete")
    assert p == Progress("MOSS audio analysis", 2, 4)
    p.read("  OpenRouter: chunk 1/3 cache hit")
    assert (p.done, p.total) == (1, 3)
    p.read("  chunk 3/4: id=3")
    assert (p.done, p.total) == (3, 4)
    p.read("[8] Finalize...")
    assert p == Progress("Finalize")


def test_progress_keeps_job_diagnostics_only():
    p = Progress()
    p.read("WARNING Transcript validation warning: Check the imported text")
    p.read("Warning: transcript: Check the imported text")
    p.read("Cohere warning: empty chunks ['a']")
    assert p.warning_count == 2
    for index in range(MAX_WARNINGS):
        p.read(f"Warning: Inspect chunk {index}")
    assert p.warning_count == MAX_WARNINGS + 2
    assert len(p.warnings) == MAX_WARNINGS
    assert p.warnings[0] == "transcript: Check the imported text"
    assert p.warnings[-1] == f"Inspect chunk {MAX_WARNINGS - 1}"
    p.read("segmentwright: Output already exists")
    p.read("Unrelated worker chatter")
    assert p.failure == "Output already exists"


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from segmentwright.gui.window import Window

    app = QApplication.instance() or QApplication([])
    ui = Window(QSettings(str(tmp_path / "prefs.ini"), QSettings.IniFormat))
    ui.show()
    app.processEvents()
    yield ui
    if ui.process.processId():
        ui.stop()
        ui.process.waitForFinished(5000)
    ui.close()


def test_cli_import_error_and_retry(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    # The actual CLI rejects malformed JSON before loading any audio models.
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    media, transcript = tmp_path / "clip.wav", tmp_path / "text.json"
    media.touch()
    transcript.write_text('{"version":')
    window.select(media)
    window.apply_choices(Choices("", TRANSCRIPT, options={"--transcript": str(transcript)}))
    messages = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: messages.append(box.informativeText()))
    window.action.click()
    assert window.process.waitForFinished(10000)
    assert window.mode == "error"
    window.hint.click()
    assert "Import transcript" in messages[-1]
    assert "line 1 column 12" in messages[-1]
    assert "Settings" in messages[-1] and "Verbose" not in messages[-1]

    window.action.click()
    assert window.mode == "ready"
    # Simulate an otherwise successful silent job, including a final unterminated log line.
    worker = """
import pathlib, sys
pathlib.Path(sys.argv[1]).write_text("\\n")
print("Warning: transcript: All transcript chunks are empty", file=sys.stderr)
print("Success: wrote 0 cues to file.srt in 1.0s", end="", file=sys.stderr)
"""
    start = window.process.start
    monkeypatch.setattr(
        window.process,
        "start",
        lambda exe, args: start(exe, ["-c", worker, str(window.output)]),
    )
    window.action.click()
    assert window.process.waitForFinished(5000)
    assert window.mode == "done" and "0 cues" in window.hint.text()
    window.tools["info"].click()
    assert "No subtitles were generated" in messages[-1]
    assert "All transcript chunks are empty" in messages[-1]
    assert "line 1 column 12" not in messages[-1] and not window.progress.failure
    window.reset.click()
    assert window.progress == Progress()


@pytest.mark.parametrize(
    ("failure", "help_text"),
    [
        ("CUDA is not available. Use --device cpu for speech-syntax.", "Processing → Device"),
        ("Gemini env file not found: secret-path", "Check key"),
        ("OpenRouter API key not found; expected secret-path", "Check key"),
    ],
)
def test_job_details_keep_actionable_preflight_error(window, failure, help_text):
    window.progress.read("[1] Preflight... (en)")
    window.progress.read("Failed: RuntimeError: " + failure)
    window.progress.read("Rerun with --artifacts PATH to preserve diagnostic files.")
    window.progress.read("Run again with --verbose for full logs.")
    details = window.failure_details()
    assert "Preflight" in details and help_text in details
    assert all(word not in details for word in ("Verbose", "Artifacts", "secret-path"))


def test_review_warning_on_success(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    media = tmp_path / "clip.wav"
    media.touch()
    window.select(media)
    window.output.touch()
    window.progress.read("Warning: Check timing on 1 cue(s), starting at cue 1.")
    window.progress.read("Success: wrote 1 cue to clip.srt in 1.0s")
    window.show_mode("done")
    assert "1 cue" in window.hint.text() and "1 warning" in window.hint.text()
    messages = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: messages.append(box.informativeText()))
    window.hint.click()
    assert "Check timing" in messages[-1] and str(window.output) in messages[-1]


def test_many_warnings_keep_early_and_final_diagnostics(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    media = tmp_path / "clip.wav"
    media.touch()
    window.select(media)
    window.progress.read("Warning: Could not confirm deletion of Gemini upload.")
    for index in range(MAX_WARNINGS):
        window.progress.read(f"Warning: Check reading speed in chunk {index}")
    window.progress.read("Warning: Check timing on cue 1.")
    window.show_mode("done")
    messages = []
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda box: messages.append((box.informativeText(), box.detailedText())),
    )
    window.tools["info"].click()
    summary, details = messages[0]
    assert "Gemini upload" in summary and "Check timing" in summary
    assert "reading speed" not in summary and "reading speed" in details
    assert "2 warnings omitted" in details


def test_app_icons_and_theme_switch(window, monkeypatch):
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QDialog

    from segmentwright.gui.art import DARK, INK, LIGHT, app_icon
    from segmentwright.gui.settings import SettingsDialog

    for icon, size in ((window.windowIcon(), 128), (app_icon(small=True), 22)):
        image = icon.pixmap(size, size).toImage()
        assert not image.isNull()
        assert image.pixelColor(0, 0).alpha() == 0
        assert image.pixelColor(image.width() // 2, image.height() // 2).name() == INK

    def toggle(dialog):
        dialog.dark.click()
        assert dialog.palette().color(QPalette.Window).name() != window.theme.background
        return QDialog.Accepted

    monkeypatch.setattr(SettingsDialog, "exec", toggle)
    for theme in (DARK, LIGHT):
        window.preferences()
        assert window.theme == window.orbit.theme == theme
        assert window.palette().color(QPalette.Window).name() == theme.background
        assert window.palette().color(QPalette.HighlightedText).name() == INK


def test_media_choice_does_not_start_generation(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    media = tmp_path / "input.wav"
    media.touch()
    (tmp_path / "input.srt").touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(media), ""))
    window.orbit.click()
    assert window.mode == "ready" and not window.process.processId()
    assert window.output == tmp_path / "input (2).srt"
    window.set_choice("style", "json")
    assert window.output == tmp_path / "input.json"
    window.output.write_text("preserve")
    monkeypatch.setattr(QMessageBox, "information", lambda *_: None)
    window.action.click()
    assert not window.process.processId()
    assert window.output == tmp_path / "input (2).json"
    assert (tmp_path / "input.json").read_text() == "preserve"
    window.clear()
    assert window.mode == "idle" and window.output is None


@pytest.mark.parametrize("result", ["done", "error", "cancel"])
def test_child_lifecycle(window, tmp_path, monkeypatch, result):
    media = tmp_path / "clip.wav"
    media.touch()
    window.select(media)
    # Exercise real process startup, signal handling and shutdown without model workers.
    worker = {
        "done": "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()",
        "error": "raise SystemExit(1)",
        "cancel": "import time; time.sleep(30)",
    }[result]
    start = window.process.start
    monkeypatch.setattr(
        window.process,
        "start",
        lambda exe, args: start(exe, ["-c", worker, str(window.output)]),
    )
    window.action.click()
    assert window.mode == "running" and not window.acceptDrops()
    if result == "cancel":
        assert window.process.waitForStarted(3000)
        assert os.getpgid(window.process.processId()) == window.process.processId()
        window.cancel.click()
        assert window.stopping
    assert window.process.waitForFinished(5000)
    assert window.mode == ("ready" if result == "cancel" else result)
    assert window.acceptDrops() and not window.kill_timer.isActive()
    if result == "error":
        window.action.click()
        assert window.mode == "ready" and window.media == media


def choose(box, value):
    index = box.findData(value)
    assert index >= 0
    box.setCurrentIndex(index)


def test_output_settings_and_import(window):
    from PySide6.QtWidgets import QPushButton

    from segmentwright.gui.settings import SettingsDialog

    assert window.language.text().strip() == "English"
    assert window.style.text().strip() == "Standard subtitles"
    dialog = SettingsDialog(window)
    assert [dialog.nav.item(i).text() for i in range(dialog.nav.count())] == [
        "Transcription",
        "Output",
        "Processing",
    ]
    assert not any("CLI" in button.text() for button in dialog.findChildren(QPushButton))
    assert dialog.controls["--asr"].accessibleName() == "ASR model"
    assert dialog.controls["--language"].accessibleName() == "Language"
    dialog.refresh_pages("Output")
    assert dialog.controls["--subtitle-style"].accessibleName() == "Subtitle style"
    assert dialog.controls["--max-lines"].placeholderText() == "2"
    choose(dialog.controls["--subtitle-style"], "compact")
    assert dialog.controls["--max-lines"].placeholderText() == "1"
    assert "--max-lines" not in dialog.draft().options
    dialog.controls["--max-lines"].setText("3")
    assert not dialog.apply.isEnabled() and "Max lines" in dialog.error.text()
    dialog.controls["--max-lines"].clear()
    choose(dialog.controls["--transcribe-only"], True)
    assert set(dialog.controls) == {"--transcribe-only"}
    assert dialog.draft().style == "json"
    dialog.refresh_pages("Processing")
    assert "--device" in dialog.controls and "--speech-batch-size" not in dialog.controls
    dialog.refresh_pages("Transcription")
    choose(dialog.source, TRANSCRIPT)
    assert not dialog.apply.isEnabled()
    assert dialog.controls["--language"].currentData() == ""
    dialog.controls[TRANSCRIPT].setText("test.json")
    assert dialog.apply.isEnabled() and dialog.draft().style == "compact"
    assert "--asr" not in dialog.controls and dialog.draft().options[TRANSCRIPT] == "test.json"


def test_custom_model_menu_opens_editor_and_respects_cancel(window, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from segmentwright.gui.settings import SettingsDialog

    monkeypatch.setattr(window, "popup", lambda *_: "openrouter")
    seen = []

    def edit(dialog):
        assert dialog.source.currentData() == "OpenRouter"
        field = dialog.controls["--openrouter-model"]
        seen.append(field.text())
        assert field.selectedText() == field.text()
        field.clear()
        assert not dialog.apply.isEnabled() and "model ID" in dialog.error.text()
        field.setText("missing-slash")
        assert not dialog.apply.isEnabled()
        field.setText("example/audio-model")
        assert dialog.apply.isEnabled()
        return QDialog.Rejected if len(seen) == 1 else QDialog.Accepted

    monkeypatch.setattr(SettingsDialog, "exec", edit)
    window.models()
    assert window.choices.model == "cohere"
    window.models()
    assert seen == [defaults.DEFAULT_MODEL, defaults.DEFAULT_MODEL]
    assert window.choices.model == "openrouter"
    assert window.choices.model_id == "example/audio-model"
    assert window.choices.model_id in window.model.text()
    assert window.settings.value("openrouterModel") == "example/audio-model"


def test_openrouter_custom_and_named_preset_have_distinct_settings(window):
    from segmentwright.gui.settings import SettingsDialog

    dialog = SettingsDialog(window, model="openrouter")
    assert dialog.controls["--openrouter-model"].text() == defaults.DEFAULT_MODEL
    assert dialog.config.scribe.model == defaults.DEFAULT_MODEL
    assert dialog.config.scribe.preset is None
    dialog.controls["--openrouter-model"].setText("company/other")
    choose(dialog.controls["--asr"], "mai-transcribe-2.5")
    assert "--openrouter-model" not in dialog.controls
    assert dialog.config.scribe.model == PRESETS["mai-transcribe-2.5"].model
    assert dialog.config.scribe.preset == "mai-transcribe-2.5"
    choose(dialog.controls["--asr"], "openrouter")
    assert dialog.config.scribe.model == "company/other"


@pytest.mark.parametrize("model", ["gemini", *OPENROUTER])
def test_cloud_credentials_and_confirmation(window, monkeypatch, tmp_path, model):
    from PySide6.QtWidgets import QMessageBox

    from segmentwright.gui.settings import SettingsDialog

    media = tmp_path / "sample & test.wav"
    media.touch()
    window.select(media)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    dialog = SettingsDialog(window)
    if model == "gemini":
        choose(dialog.source, "Google")
        key = "GEMINI_API_KEY"
    else:
        choose(dialog.source, "OpenRouter")
        choose(dialog.controls["--asr"], model)
        key = "OPENROUTER_API_KEY"
    env = tmp_path / "example.env"
    dialog.controls["--env-file"].setText(str(env))
    dialog.key_check.click()
    assert dialog.key_check.text() == "Key not found"
    env.write_text(f"{key}=synthetic-value")
    dialog.key_check.click()
    assert dialog.key_check.text() == "Key found"
    if model == "gemini":
        dialog.refresh_pages("Gemini")
        dialog.controls["--prompt-text"].setPlainText("--literal 'quoted' & text")
        assert not dialog.controls["--prompt-preset"].isEnabled()
    window.apply_choices(dialog.draft())
    window.settings.sync()
    stored = Path(window.settings.fileName()).read_text()
    assert "synthetic-value" not in stored and str(env) not in stored
    args = window.choices.validated_arguments(media, window.output)
    assert "synthetic-value" not in " ".join(args)
    if model == "gemini":
        assert cli.build_parser().parse_args(args).prompt_text == "--literal 'quoted' & text"
    notices, launches = [], []
    monkeypatch.setattr(window.process, "start", lambda exe, args: launches.append(args))

    def confirm(box):
        notices.append(box.text() + box.informativeText())
        assert box.defaultButton() == box.button(QMessageBox.Cancel)
        return QMessageBox.Cancel if len(notices) == 1 else QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec", confirm)
    window.start()
    assert not launches and window.mode == "ready"
    assert window.choices.model_id in notices[0] and "synthetic-value" not in notices[0]
    assert window.choices.provider in notices[0]
    window.start()
    assert launches == [["-u", "-m", "segmentwright.cli", *args]]
    window.finished(1)
