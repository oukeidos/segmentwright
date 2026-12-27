"""Desktop preferences grouped around the recording, output and local processing."""

import re
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import cli
from ..config import DEFAULT_ENV_FILE, DEFAULT_RESEGMENTATION_MODEL
from ..env import load_gemini_api_key
from ..languages import LANGUAGES
from ..scribe import defaults
from ..scribe.config import resolve_openrouter_api_key
from ..subtitle_spec import resolve_spec
from .art import DARK, HIGHLIGHT, INK, LIGHT, PRIMARY_BUTTON, icon, pen
from .job import FLAGS, LOCAL, MODEL_NAMES, OPENROUTER, PARSER, TRANSCRIPT, Choices

HINTS = {
    "--env-file": str(DEFAULT_ENV_FILE),
    "--openrouter-model": "provider/model",
    "--gemini-model": "Gemini model ID",
    "--transcript": "Choose a transcript file",
    "--prompt-text": "Optional instructions that replace the prompt preset",
    "--alignment-model": "Cohere",
    "--resegmentation-model": DEFAULT_RESEGMENTATION_MODEL,
}
LABELS = {
    "--asr": "ASR model",
    "--env-file": "Key file",
    "--openrouter-model": "Model ID",
    "--gemini-model": "Gemini model",
    "--transcribe-only": "Format",
    "--gemini-thinking-level": "Thinking level",
    "--gemini-temperature": "Temperature",
    "--prompt-text": "Custom prompt",
    "--no-haas-speaker-split": "Haas speaker split",
    "--max-cps": "Max CPS",
    "--strict-cps": "Strict CPS",
    "--min-cue-duration": "Min cue duration (s)",
    "--max-cue-duration": "Max cue duration (s)",
    "--no-resegmentation-preserve-line-breaks": "Preserve line breaks",
    "--resegmentation-model": "Model",
    "--resegmentation-prompt": "Prompt",
    "--target-chunk-sec": "Target length (s)",
    "--max-chunk-sec": "Max length (s)",
}
TOOLTIPS = {
    "--asr": "Choose a speech recognition model.",
    "--env-file": "Choose a local .env file containing the API key.",
    "--language": "Spoken language of the recording.",
    "--device": "Use CPU on a computer without a compatible NVIDIA GPU.",
    "--max-cps": "Maximum reading speed in characters per second.",
    "--strict-cps": "Stop if a subtitle would exceed the reading speed limit.",
    "--no-haas-speaker-split": "Split Haas audio at speaker changes.",
    "--no-resegmentation-preserve-line-breaks": "Keep existing line breaks during resegmentation.",
    "--speech-batch-size": "Reduce this value to use less memory during subtitle alignment.",
    "--cohere-batch-size": "Reduce this value to use less memory during transcription.",
    "--transcribe-only": "Save timed subtitles or a reusable transcript.",
    "--segmentation": "Choose how to split the transcript into subtitles.",
}
VALUES = {
    "cpu": "CPU",
    "cuda": "CUDA",
    "auto": "Automatic",
    "llm": "Local LLM",
    "speech-syntax": "Speech syntax",
    "keep-lines": "Keep lines",
    "ja-classic": "Japanese classic",
}
SOURCES = {
    "Local": "Local",
    "Google": "Google Gemini",
    "OpenRouter": "OpenRouter",
    TRANSCRIPT: "Existing transcript",
}


def field_label(flag):
    return LABELS.get(flag, flag.removeprefix("--").replace("-", " ").capitalize())


def readable_text(text):
    message = str(text).removeprefix("segmentwright: ").split("Run: segmentwright")[0].strip()
    return re.sub(r"(?<!\S)--[a-z][a-z-]*", lambda m: field_label(m[0]), message)


class Dropdown(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            arrow = icon("down", self.palette().color(QPalette.Text).name())
            arrow.paint(painter, self.width() - 24, self.height() // 2 - 7, 14, 14)

    def wheelEvent(self, event):
        # Scrolling a long page should never change the selected model.
        event.ignore()


class Toggle(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.setPen(pen(INK, 1.8))
                y = self.height() // 2
                painter.drawLine(4, y, 7, y + 3)
                painter.drawLine(7, y + 3, 12, y - 3)


def select_path(parent, flag, edit):
    filters = "Transcript (*.json);;All (*)" if flag == "--transcript" else "All files (*)"
    selected, _ = QFileDialog.getOpenFileName(parent, field_label(flag), edit.text(), filters)
    if selected:
        edit.setText(selected)


class SettingsDialog(QDialog):
    def __init__(self, parent, page="Transcription", *, model=None):
        super().__init__(parent)
        self.setWindowTitle("Segmentwright")
        self.resize(746, 580)
        self.setMinimumSize(666, 480)
        self.values = parent.choices.fields()
        self.controls = {}
        self.last_models = {
            "Local": "cohere",
            "OpenRouter": "mai-transcribe-2.5",
            "Google": "gemini",
            TRANSCRIPT: TRANSCRIPT,
        }
        if model:
            self.values["--asr"] = model
            self.values["--language"] = self.values["--language"] or "en"
        self.nav = QListWidget()
        self.nav.currentTextChanged.connect(self.show_page)
        self.dark = Toggle("Dark mode")
        self.dark.setChecked(parent.dark)
        self.dark.toggled.connect(self.apply_theme)
        side = QWidget()
        side.setFixedWidth(176)
        side.setObjectName("sidebar")
        sidebar = QVBoxLayout(side)
        sidebar.setContentsMargins(14, 24, 14, 24)
        sidebar.setSpacing(20)
        title = QLabel("Settings")
        title.setObjectName("heading")
        title.setContentsMargins(10, 0, 0, 0)
        sidebar.addWidget(title)
        sidebar.addWidget(self.nav)
        sidebar.addWidget(self.dark, 0, Qt.AlignHCenter)

        self.heading = QLabel()
        self.heading.setObjectName("heading")
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.error = QLabel()
        self.error.setTextFormat(Qt.PlainText)
        self.error.setObjectName("error")
        self.error.setWordWrap(True)
        self.apply = QPushButton("Apply")
        self.apply.setObjectName("primary")
        self.apply.clicked.connect(self.accept)
        self.apply.setDefault(True)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        reset = QPushButton("Reset")
        reset.setObjectName("secondary")
        reset.setToolTip("Restore default job settings")
        reset.clicked.connect(self.reset)
        actions = QHBoxLayout()
        actions.addWidget(reset)
        actions.addStretch()
        actions.addWidget(cancel)
        actions.addWidget(self.apply)
        content = QVBoxLayout()
        content.setContentsMargins(26, 24, 24, 20)
        content.setSpacing(14)
        content.addWidget(self.heading)
        content.addWidget(self.scroll, 1)
        content.addWidget(self.error)
        content.addLayout(actions)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(side)
        layout.addLayout(content, 1)
        self.apply_theme()
        self.refresh_pages(page)
        if model == "openrouter":
            self.focus_model_id()

    def apply_theme(self):
        c = DARK if self.dark.isChecked() else LIGHT
        self.setPalette(c.palette())
        self.setStyleSheet(f"""
            QDialog, QWidget#fields, QScrollArea {{ background: {c.background}; }}
            QWidget#sidebar, QListWidget {{ background: {c.hover}; }}
            QWidget {{ color: {c.text}; font-size: 14px; }}
            QLabel#heading {{ font-weight: 600; font-size: 20px; }}
            QLabel#note, QCheckBox {{ color: {c.muted}; font-size: 13px; }}
            QLabel#section {{ font-weight: 600; color: {c.muted}; font-size: 13px;
                padding-top: 12px; padding-bottom: 3px; }}
            QLabel#error {{ color: {c.error}; }}
            QListWidget {{ border: none; outline: none; }}
            QListWidget::item {{ padding: 11px 12px; border-radius: 9px; }}
            QListWidget::item:selected {{ color: {c.accent}; background: {c.background};
                font-weight: 600; }}
            QComboBox, QLineEdit, QPlainTextEdit {{
                background: {c.background}; border: 1px solid {c.rule}; border-radius: 8px;
                padding: 6px 9px; placeholder-text-color: {c.muted};
                selection-background-color: {HIGHLIGHT}; selection-color: {INK};
            }}
            QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {c.accent}; }}
            QComboBox::drop-down {{ width: 27px; border: none; }}
            QComboBox QAbstractItemView {{ background: {c.background}; }}
            QScrollBar:vertical {{ width: 8px; background: transparent; }}
            QScrollBar::handle:vertical {{ background: {c.rule}; border-radius: 4px;
                min-height: 28px; }}
            QScrollBar::sub-line:vertical, QScrollBar::add-line:vertical {{ height: 0; }}
            QScrollBar::sub-page:vertical, QScrollBar::add-page:vertical {{ background: none; }}
            QCheckBox {{ spacing: 8px; }}
            QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {c.muted};
                border-radius: 5px; background: {c.background}; }}
            QCheckBox::indicator:checked {{ background: {HIGHLIGHT}; border-color: {HIGHLIGHT}; }}
            QCheckBox::indicator:focus {{ border-color: {c.accent}; }}
            QPushButton#secondary {{ background: transparent; color: {c.muted}; }}
            QPushButton {{ padding: 8px 14px; background: {c.hover};
                border: 1px solid transparent; border-radius: 9px; }}
            {PRIMARY_BUTTON}
            QPushButton#primary {{ padding: 8px 24px; }}
            QPushButton:hover, QPushButton:focus {{ border-color: {c.accent}; }}
            QPushButton:disabled, QPushButton#primary:disabled {{
                color: {c.muted}; background: {c.hover};
            }}
        """)

    def draft(self):
        return Choices.from_fields(self.values)

    def reset(self):
        self.values = Choices("en").fields()
        self.refresh_pages("Transcription")

    def refresh_pages(self, current):
        pages = list(self.draft().pages())
        self.nav.blockSignals(True)
        self.nav.clear()
        self.nav.addItems(pages)
        self.nav.setCurrentRow(pages.index(current) if current in pages else 0)
        self.nav.blockSignals(False)
        self.show_page(self.nav.currentItem().text())

    def show_page(self, page):
        choices = self.draft()
        self.heading.setText(page)
        fields = QWidget()
        fields.setObjectName("fields")
        layout = QGridLayout(fields)
        layout.setContentsMargins(0, 4, 8, 6)
        layout.setHorizontalSpacing(18)
        layout.setVerticalSpacing(11)
        layout.setColumnStretch(1, 1)
        self.controls.clear()
        self.key_check = None

        def add_row(label, field, control):
            name = QLabel(label)
            name.setToolTip(control.toolTip())
            name.setBuddy(control)
            control.setAccessibleName(label)
            row = layout.rowCount()
            layout.addWidget(name, row, 0)
            layout.addWidget(field, row, 1)

        def note(text):
            hint = QLabel(text)
            hint.setTextFormat(Qt.PlainText)
            hint.setObjectName("note")
            hint.setWordWrap(True)
            layout.addWidget(hint, layout.rowCount(), 0, 1, 2)

        if page == "Transcription":
            source = Dropdown()
            for key, name in SOURCES.items():
                source.addItem(name, key)
            provider = TRANSCRIPT if choices.model == TRANSCRIPT else choices.provider
            self.last_models[provider] = choices.model
            source.setCurrentIndex(source.findData(provider))
            source.currentIndexChanged.connect(
                lambda: self.changed("--asr", self.last_models[source.currentData()])
            )
            self.source = source
            add_row("Source", source, source)

        for section, flags in choices.pages()[page].items():
            if section:
                header = QLabel(section)
                header.setObjectName("section")
                layout.addWidget(header, layout.rowCount(), 0, 1, 2)
            for flag in flags:
                if flag == "--asr" and choices.model in ("gemini", TRANSCRIPT):
                    continue
                if flag in ("--max-cue-duration", "--strict-cps"):
                    continue
                label = field_label(flag)
                field = self.make_field(flag)
                if flag == "--min-cue-duration":
                    label = "Cue duration (s)"
                    field = self.pair(field, QLabel("to"), self.make_field("--max-cue-duration"))
                elif flag == "--max-cps":
                    field = self.pair(field, self.make_field("--strict-cps"))
                add_row(label, field, self.controls[flag])
            if section == "API access":
                self.key_check = QPushButton("Check key")
                self.key_check.clicked.connect(self.check_key)
                key = (
                    "GEMINI_API_KEY or GOOGLE_API_KEY"
                    if choices.model == "gemini"
                    else defaults.DEFAULT_OPENROUTER_API_KEY_ENV
                )
                self.key_check.setToolTip(f"Look for {key} on this computer.")
                help_text = QLabel(
                    f"{choices.provider} receives audio for transcription.\nCharges may apply."
                )
                help_text.setObjectName("note")
                line = QHBoxLayout()
                line.addWidget(help_text, 1)
                line.addWidget(self.key_check)
                layout.addLayout(line, layout.rowCount(), 0, 1, 2)
            elif page == "Transcription" and choices.model == "openrouter":
                note("Choose a model that accepts audio. Custom models skip preset options.")
        if page == "Transcription" and choices.model == TRANSCRIPT:
            note("Use the transcript with the original recording to create timed subtitles.")
        if page == "Output" and not choices.engine:
            note("Save a JSON transcript for later use. Subtitle timing and layout are skipped.")
        if page == "Processing" and any("batch-size" in flag for flag in self.controls):
            note("Smaller batches use less memory. Leave fields empty to use the model defaults.")
        layout.setRowStretch(layout.rowCount(), 1)
        previous = self.scroll.takeWidget()
        if previous:
            previous.deleteLater()
        self.scroll.setWidget(fields)
        self.scroll.verticalScrollBar().setValue(0)
        self.validate()

    @staticmethod
    def pair(*widgets):
        field = QWidget()
        line = QHBoxLayout(field)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(10)
        for widget in widgets:
            line.addWidget(widget, int(isinstance(widget, QLineEdit)))
        return field

    def make_field(self, flag):
        action = FLAGS[flag]
        value = self.values.get(flag, "")
        if action.choices or flag == "--transcribe-only":
            control = Dropdown()
            if flag == "--asr":
                for key in LOCAL if self.draft().provider == "Local" else OPENROUTER:
                    control.addItem(MODEL_NAMES[key], key)
            elif flag == "--language":
                if self.values["--asr"] == TRANSCRIPT:
                    control.addItem("From transcript", "")
                for key, lang in LANGUAGES.items():
                    control.addItem(lang.name, key)
            elif flag == "--transcribe-only":
                control.addItem("Subtitles (SRT)", False)
                control.addItem("Transcript only (JSON)", True)
            else:
                if flag not in ("--segmentation", "--subtitle-style", "--device"):
                    control.addItem("Automatic", "")
                for item in action.choices:
                    control.addItem(VALUES.get(item, item.replace("-", " ").capitalize()), item)
            control.setCurrentIndex(control.findData(value))
            control.currentIndexChanged.connect(lambda: self.changed(flag, control.currentData()))
        elif action.nargs == 0:
            control = Toggle()
            inverted = flag.startswith("--no-")
            control.setChecked(bool(self.values.get(flag, action.default)) != inverted)
            if flag == "--strict-cps":
                control.setText("Strict CPS")
            elif flag == "--speaker-markers":
                control.setText("Mark speaker changes")
            control.toggled.connect(lambda checked: self.changed(flag, checked != inverted))
            control.setMinimumHeight(30)
        elif flag == "--prompt-text":
            control = QPlainTextEdit(value)
            control.setPlaceholderText(HINTS[flag])
            control.setFixedHeight(95)
            control.textChanged.connect(lambda: self.changed(flag, control.toPlainText()))
        else:
            control = QLineEdit(str(value))
            control.setClearButtonEnabled(True)
            control.setPlaceholderText(HINTS.get(flag, "Automatic"))
            control.textChanged.connect(lambda text: self.changed(flag, text.strip()))
        self.controls[flag] = control
        control.setAccessibleName(field_label(flag))
        control.setToolTip(TOOLTIPS.get(flag, readable_text(action.help or "")))
        if action.type is not Path:
            return control
        browse = QPushButton("Browse")
        browse.clicked.connect(lambda: select_path(self, flag, control))
        return self.pair(control, browse)

    def focus_model_id(self):
        edit = self.controls["--openrouter-model"]
        edit.setFocus()
        edit.selectAll()

    def changed(self, flag, value):
        self.values[flag] = value
        if flag == "--asr":
            if value == TRANSCRIPT:
                self.values["--transcribe-only"] = False
                self.values["--language"] = ""
            elif not self.values["--language"]:
                self.values["--language"] = "en"
        if flag in ("--asr", "--segmentation", "--transcribe-only"):
            self.refresh_pages(self.nav.currentItem().text())
            if flag == "--asr" and value == "openrouter":
                self.focus_model_id()
            elif flag in self.controls:
                self.controls[flag].setFocus()
            else:
                self.source.setFocus()
        else:
            self.validate()

    def validate(self):
        choices = self.draft()
        if "--max-lines" in self.controls and choices.language:
            self.show_layout_defaults(choices)
        if "--prompt-preset" in self.controls:
            self.controls["--prompt-preset"].setEnabled(not self.values.get("--prompt-text"))
        if self.key_check:
            self.key_check.setText("Check key")
        error = ""
        try:
            args = choices.arguments(Path("input.wav"), Path("output" + choices.suffix))
            self.config = cli.build_config(PARSER.parse_args(args))
        except (ValueError, OSError, RuntimeError) as exc:
            error = readable_text(exc)
        else:
            if choices.model != TRANSCRIPT:
                for flag, number in (
                    ("--target-chunk-sec", self.config.target_chunk_sec),
                    ("--max-chunk-sec", self.config.max_chunk_sec),
                ):
                    if flag in self.controls:
                        self.controls[flag].setPlaceholderText(f"{number:g}")
                if self.config.target_chunk_sec > self.config.max_chunk_sec:
                    error = "Target length must not exceed the maximum chunk length."
        self.error.setText(error)
        self.error.setVisible(bool(error))
        self.apply.setEnabled(not error)
        if self.key_check:
            self.key_check.setEnabled(not error)

    def show_layout_defaults(self, choices):
        layout = resolve_spec(choices.language, SimpleNamespace(subtitle_style=choices.style))
        for flag, value in (
            ("--max-chars-per-line", layout.standard),
            ("--max-lines", layout.max_lines),
            ("--max-cps", 1000 / layout.ms_per_char),
            ("--min-cue-duration", layout.min_ms / 1000),
            ("--max-cue-duration", layout.max_ms / 1000),
        ):
            self.controls[flag].setPlaceholderText(f"{value:g}")

    def check_key(self):
        try:
            if self.config.scribe is None:
                load_gemini_api_key(self.config.env_file)
            else:
                resolve_openrouter_api_key(self.config.scribe)
        except (OSError, ValueError):
            self.key_check.setText("Key not found")
        else:
            self.key_check.setText("Key found")
