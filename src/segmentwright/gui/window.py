"""Compact single-job desktop UI for the Segmentwright CLI."""

import os
import signal
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QLocale, QPoint, QProcess, QRectF, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..config import SUPPORTED_INPUT_EXTENSIONS
from ..languages import LANGUAGES
from ..logging_utils import format_count
from .art import DARK, LIGHT, PRIMARY_BUTTON, Orbit, app_icon, icon, pen
from .job import (
    LOCAL,
    MODEL_NAMES,
    OPENROUTER,
    OUTPUTS,
    TRANSCRIPT,
    Choices,
    Progress,
    available,
    destination,
)
from .settings import VALUES, SettingsDialog, readable_text

LANGUAGE_LABELS = {code: lang.name for code, lang in LANGUAGES.items()}
MEDIA = " ".join("*" + ext for ext in sorted(SUPPORTED_INPUT_EXTENSIONS))


def button(text, action, name="", *, dropdown=False):
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.TabFocus)
    b.setFixedHeight(36)
    b.clicked.connect(action)
    if dropdown:
        b.setLayoutDirection(Qt.RightToLeft)
        b.setIconSize(QSize(13, 13))
    return b


def row(*widgets) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(4)
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget, 0, Qt.AlignCenter)
    return layout


class Window(QWidget):
    def __init__(self, settings: QSettings):
        super().__init__(None, Qt.Window | Qt.FramelessWindowHint)
        self.setWindowTitle("Segmentwright")
        self.setWindowIcon(app_icon())
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(400, 480)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()
        self.settings = settings
        self.dark = settings.value("dark", False, type=bool)
        language = settings.value("language", "en")
        device = settings.value("device", "auto")
        style = settings.value("style", "standard")
        self.choices = Choices(
            language=language if language in LANGUAGES else "en",
            device=device if device in ("auto", "cuda", "cpu") else "auto",
            style=style if style in OUTPUTS else "standard",
            markers=settings.value("markers", True, type=bool),
        )
        model = settings.value("model", "cohere")
        if model != TRANSCRIPT and available(model, self.choices.language, self.choices.device):
            self.choices.model = model
        if saved_id := settings.value("openrouterModel", "", type=str):
            self.choices.options["--openrouter-model"] = saved_id
        self.media = self.output = self.output_base = None
        self.mode = "idle"
        self.progress = Progress()
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.setUnixProcessParameters(QProcess.UnixProcessFlag.CreateNewSession)
        self.process.started.connect(self.interrupt_if_stopping)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.kill_timer = QTimer(self)
        self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(lambda: self.interrupt(signal.SIGKILL))
        self.build_window()
        self.apply_theme()
        self.show_mode("idle")
        QShortcut(QKeySequence.Open, self, activated=self.pick_media)
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.preferences)
        QShortcut(QKeySequence.Close, self, activated=self.close)
        QShortcut(Qt.Key_Escape, self, activated=self.clear)

    def build_window(self):
        logo = QLabel()
        logo.setPixmap(app_icon(small=True).pixmap(22, 22))
        brand = QLabel("Segmentwright")
        brand.setObjectName("brand")
        self.tools = {}
        for name, title, action in (
            ("settings", "Settings", self.preferences),
            ("info", "Job details", self.show_details),
            ("minimize", "Minimize", self.showMinimized),
            ("close", "Close", self.close),
        ):
            tool = button("", action, "tool")
            tool.setFixedWidth(30)
            tool.setIconSize(QSize(18, 18))
            tool.setToolTip(title)
            tool.setAccessibleName(title)
            self.tools[name] = tool
        header = row(logo, brand, None, *self.tools.values())
        header.setContentsMargins(7, 0, 0, 0)
        self.model = button("", self.models, "model", dropdown=True)
        self.orbit = Orbit()
        self.orbit.clicked.connect(self.pick_media)
        self.title = button("", self.pick_media, "title")
        self.title.setFixedHeight(32)
        self.hint = button("", self.hint_clicked, "hint")
        self.hint.setFixedHeight(32)
        self.action = button("", self.perform, "primary")
        self.action.setFixedHeight(36)
        self.action.setMinimumWidth(126)
        self.language = button("", self.languages, "choice", dropdown=True)
        self.style = button("", self.formats, "choice", dropdown=True)
        self.arrow = QLabel()
        self.reset = button("New file", self.clear)
        self.cancel = button("Stop", self.stop, "stop")
        foot = row(None, self.language, self.arrow, self.style, self.reset, self.cancel, None)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 16)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addSpacing(9)
        layout.addWidget(self.model, 0, Qt.AlignCenter)
        layout.addStretch()
        layout.addWidget(self.orbit, 0, Qt.AlignCenter)
        layout.addSpacing(2)
        layout.addWidget(self.title, 0, Qt.AlignCenter)
        layout.addWidget(self.hint, 0, Qt.AlignCenter)
        layout.addSpacing(12)
        layout.addWidget(self.action, 0, Qt.AlignCenter)
        layout.addStretch()
        layout.addLayout(foot)

    def apply_theme(self):
        c = self.theme = self.orbit.theme = DARK if self.dark else LIGHT
        QApplication.setPalette(c.palette())
        for name, tool in self.tools.items():
            tool.setIcon(icon(name, c.muted))
        self.arrow.setPixmap(icon("arrow", c.muted).pixmap(17, 17))
        self.cancel.setIcon(icon("stop", c.muted))
        for b in (self.language, self.style):
            b.setIcon(icon("down", c.muted))
        if self.mode in ("idle", "ready"):
            self.model.setIcon(icon("down", c.muted))
        if self.mode == "ready":
            self.hint.setIcon(icon("folder", c.muted))
        self.setStyleSheet(f"""
            QWidget {{ color: {c.text}; font-size: 14px; }}
            QLabel#brand {{ font-size: 16px; font-weight: 600; padding-left: 4px; }}
            QPushButton#title {{ font-size: 17px; font-weight: 600; }}
            QPushButton {{ background: transparent; border: 1px solid transparent;
                border-radius: 10px; padding: 0 11px; font-weight: 500; }}
            QPushButton:hover, QPushButton:pressed {{ background: {c.hover}; }}
            QPushButton:focus {{ border-color: {c.accent}; }}
            QPushButton#tool {{ padding: 0; }}
            QPushButton#choice {{ padding: 0 4px; font-size: 13px; }}
            QPushButton#model, QPushButton#stop {{ color: {c.muted}; }}
            QPushButton#hint {{ color: {c.muted}; font-size: 13px; font-weight: 400; }}
            {PRIMARY_BUTTON}
            QPushButton#primary {{ padding: 0 20px; border-radius: 18px; }}
            QMenu {{ background: {c.background}; border: 1px solid {c.rule}; padding: 6px; }}
            QMenu::item {{ padding: 8px 22px 8px 27px; border-radius: 6px; }}
            QMenu::item:selected {{
                background: palette(highlight); color: palette(highlighted-text);
            }}
            QMenu::item:disabled {{ color: {c.muted}; }}
            QMenu::separator {{ height: 1px; background: {c.rule}; margin: 5px 8px; }}
            QMessageBox, QToolTip, QTextEdit {{ background: {c.background}; color: {c.text}; }}
        """)
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(pen(self.theme.rule, 1))
            p.setBrush(QColor(self.theme.background))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 22, 22)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() < 55:
            self.windowHandle().startSystemMove()

    def popup(self, anchor, menu):
        size = menu.sizeHint()
        y = -size.height() - 4 if anchor in (self.language, self.style) else anchor.height() + 4
        x = (anchor.width() - size.width()) // 2
        action = menu.exec(anchor.mapToGlobal(QPoint(x, y)))
        menu.deleteLater()
        return action.data() if action else None

    def choose(self, anchor, labels, current, disabled=()):
        menu = QMenu(self)
        for key, title in labels.items():
            action = menu.addAction(title)
            action.setData(key)
            action.setCheckable(True)
            action.setChecked(key == current)
            action.setEnabled(key not in disabled)
        return self.popup(anchor, menu)

    def models(self):
        menu = QMenu(self)
        c = self.choices
        for title, models in [
            ("Local", LOCAL),
            ("Google", ("gemini",)),
            ("OpenRouter", OPENROUTER),
        ]:
            heading = QLabel(title)
            heading.setStyleSheet(
                f"color: {self.theme.muted}; font-size: 12px; "
                "padding: 7px 10px 3px; font-weight: 600;"
            )
            section = QWidgetAction(menu)
            section.setDefaultWidget(heading)
            section.setEnabled(False)
            menu.addAction(section)
            for key in models:
                item = menu.addAction(MODEL_NAMES[key] + ("…" if key == "openrouter" else ""))
                item.setData(key)
                item.setCheckable(True)
                item.setChecked(c.model == key)
                item.setEnabled(available(key, c.language or "en", c.device))
        menu.addSeparator()
        menu.addAction("Use transcript…").setData(TRANSCRIPT)
        menu.addAction("Transcription settings…").setData("settings")
        key = self.popup(self.model, menu)
        if key == "settings":
            self.preferences()
        elif key == "openrouter":
            self.preferences(model=key)
        elif key == TRANSCRIPT:
            selected, _ = QFileDialog.getOpenFileName(
                self, "Choose transcript", "", "Transcript (*.json)"
            )
            if selected:
                self.apply_choices(
                    replace(
                        c,
                        model=TRANSCRIPT,
                        language="",
                        style="standard" if c.style == "json" else c.style,
                        options={**c.options, "--transcript": selected},
                    )
                )
        elif key:
            self.apply_choices(replace(c, model=key, language=c.language or "en"))

    def languages(self):
        c = self.choices
        labels = dict(LANGUAGE_LABELS)
        if c.model == TRANSCRIPT:
            labels[""] = "From transcript"
        disabled = [key for key in LANGUAGES if not available(c.model, key, c.device)]
        key = self.choose(self.language, labels, c.language, disabled)
        if key is not None:
            self.set_choice("language", key)

    def formats(self):
        c = self.choices
        labels = {"standard": "Standard subtitles", "compact": "Compact subtitles"}
        if c.options.get("--segmentation", "speech-syntax") != "speech-syntax":
            labels = {"standard": VALUES[c.options["--segmentation"]] + " subtitles"}
        if c.model != TRANSCRIPT:
            labels["json"] = "Transcript only (JSON)"
        labels["settings"] = "Output settings…"
        key = self.choose(self.style, labels, c.style)
        if key == "settings":
            self.preferences("Output")
        elif key:
            self.set_choice("style", key)

    def preferences(self, page="Transcription", *, model=None):
        if self.mode not in ("idle", "ready"):
            return
        dialog = SettingsDialog(self, page, model=model)
        if dialog.exec():
            self.dark = dialog.dark.isChecked()
            self.settings.setValue("dark", self.dark)
            self.apply_theme()
            self.apply_choices(dialog.draft())
        dialog.deleteLater()

    def set_choice(self, key, value):
        self.apply_choices(replace(self.choices, **{key: value}))

    def apply_choices(self, choices):
        if self.output_base and choices.suffix != self.choices.suffix:
            self.output = destination(self.output_base, choices.suffix)
        self.choices = choices
        # Remember the selected OpenRouter ID without storing key paths or prompts.
        if choices.model == "openrouter":
            self.settings.setValue("openrouterModel", choices.model_id)
        elif "--openrouter-model" not in choices.options:
            self.settings.remove("openrouterModel")
        for key in ("language", "model", "device", "style", "markers"):
            self.settings.setValue(key, getattr(choices, key))
        self.show_mode(self.mode)

    def show_mode(self, mode):
        self.mode = self.orbit.mode = mode
        setup = mode in ("idle", "ready")
        self.setAcceptDrops(mode != "running")
        self.tools["settings"].setVisible(setup)
        self.tools["info"].setVisible(not setup)
        c = self.choices
        self.model.setEnabled(setup)
        self.model.setIcon(icon("down", self.theme.muted) if setup else QIcon())
        source = c.model_name
        if c.model != TRANSCRIPT:
            source += f"  ·  {c.provider}"
        title = self.model.fontMetrics().elidedText(source, Qt.ElideMiddle, 308)
        self.model.setText(title.replace("&", "&&") + ("  " if setup else ""))
        self.model.setAccessibleName("ASR  ·  " + source)
        self.model.setToolTip(c.model_id or c.options.get(TRANSCRIPT, ""))
        language = LANGUAGES[c.language].name if c.language else "From transcript"
        self.language.setText(language + "  ")
        self.language.setAccessibleName("Language  ·  " + language)
        self.language.setToolTip(LANGUAGE_LABELS.get(c.language, "From transcript"))
        if c.style == "json":
            output = "Transcript only (JSON)"
        elif c.engine == "speech-syntax":
            output = f"{c.style.capitalize()} subtitles"
        else:
            output = VALUES[c.engine] + " subtitles"
        self.style.setText(output + "  ")
        for widget in (self.language, self.style, self.arrow):
            widget.setVisible(setup)
        self.reset.setVisible(mode in ("done", "error"))
        self.cancel.setVisible(mode == "running")
        self.action.setVisible(mode in ("ready", "done", "error"))
        self.title.setVisible(mode != "idle")
        self.hint.setVisible(mode != "idle")
        self.orbit.setFixedHeight(192 if mode in ("idle", "running") else 118)
        self.orbit.setEnabled(setup)
        self.orbit.setCursor(Qt.PointingHandCursor if setup else Qt.ArrowCursor)
        self.orbit.dragging = False
        self.orbit.update()
        self.title.setToolTip("")
        self.title.setEnabled(setup)
        self.hint.setIcon(icon("folder", self.theme.muted) if mode == "ready" else QIcon())
        self.hint.setEnabled(mode != "running")
        self.hint.setToolTip("Job details" if mode in ("done", "error") else "")
        if mode == "idle":
            title = "Open media"
            self.orbit.setText(title)
            hint = ""
        elif mode == "ready":
            title = self.media.name
            hint = self.output.name
            self.title.setToolTip(str(self.media))
            self.hint.setToolTip(f"Change destination\n{self.output}")
            self.action.setText("Transcribe" if c.style == "json" else "Create subtitles")
        elif mode == "running":
            title, hint = self.media.name, "Starting…"
            self.cancel.setText("Stop")
            self.cancel.setEnabled(True)
        elif mode == "done":
            title = self.output.name
            warnings = self.progress.warning_count
            summary = format_count(warnings, "warning") if warnings else self.clock()
            hint = f"{self.progress.result}   ·   {summary}"
            self.title.setToolTip(str(self.output))
            self.action.setText("Show folder")
        else:
            title = "Could not finish"
            hint = "View error details"
            self.action.setText("Back to file")
        for widget, text in ((self.title, title), (self.hint, hint)):
            name = widget.fontMetrics().elidedText(text, Qt.ElideMiddle, 310)
            widget.setText(name.replace("&", "&&"))
        target = "Change file" if mode == "ready" else title
        self.orbit.setAccessibleName(target)
        tip = "Click or drop an audio or video file"
        self.orbit.setToolTip((tip if mode == "idle" else target) if setup else "")

    def hint_clicked(self):
        if self.mode in ("done", "error"):
            self.show_details()
            return
        if self.mode == "ready":
            file, _ = QFileDialog.getSaveFileName(
                self,
                "Save as",
                str(self.output),
                f"(*{self.choices.suffix})",
                options=QFileDialog.DontConfirmOverwrite,
            )
            if file:
                target = Path(file)
                if target.suffix.lower() != self.choices.suffix:
                    target = Path(file + self.choices.suffix)
                if target.is_symlink() or target.exists():
                    QMessageBox.warning(
                        self,
                        "Segmentwright",
                        "Choose a new filename.",
                    )
                    return
                self.output = self.output_base = target
                self.show_mode("ready")

    def clear_file_options(self):
        self.choices.options.pop(TRANSCRIPT, None)
        if self.choices.model == TRANSCRIPT:
            self.choices = replace(
                self.choices, model="cohere", language=self.choices.language or "en"
            )

    def clear(self):
        if self.mode == "running":
            return
        self.clear_file_options()
        self.media = self.output = self.output_base = None
        self.progress = Progress()
        self.show_mode("idle")

    def pick_media(self):
        if self.mode == "running":
            return
        file, _ = QFileDialog.getOpenFileName(self, "Open media", "", f"Media ({MEDIA});;All (*)")
        if file:
            self.select(Path(file))

    def select(self, path):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
            QMessageBox.warning(
                self,
                "Segmentwright",
                f"Choose a media file.\n{MEDIA}",
            )
            return
        if self.media and self.media != path.absolute():
            self.clear_file_options()
        self.media = self.output_base = path.absolute()
        self.output = destination(self.media, self.choices.suffix)
        self.progress = Progress()
        self.show_mode("ready")

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()
            self.orbit.dragging = True
            self.orbit.update()

    def dragLeaveEvent(self, event):
        self.orbit.dragging = False
        self.orbit.update()

    def dropEvent(self, event):
        self.dragLeaveEvent(event)
        self.select(Path(event.mimeData().urls()[0].toLocalFile()))
        event.acceptProposedAction()

    def perform(self):
        if self.mode == "ready":
            self.start()
        elif self.mode == "error":
            self.show_mode("ready")
        elif self.mode == "done":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output.parent)))

    def confirm_job(self):
        c = self.choices
        if c.provider == "Local":
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Cloud transcription")
        box.setTextFormat(Qt.PlainText)
        box.setText(f"Send audio from {self.media.name} to {c.provider}?")
        box.setInformativeText(f"{c.model_id}\nCharges may apply.")
        box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.button(QMessageBox.Ok).setText("Start job")
        return box.exec() == QMessageBox.Ok

    def start(self):
        if self.output.is_symlink() or self.output.exists():
            self.output = destination(self.output_base, self.choices.suffix)
            self.show_mode("ready")
            QMessageBox.information(
                self,
                "Segmentwright",
                "The original name is taken. Check the new filename.",
            )
            return
        try:
            args = self.choices.validated_arguments(self.media, self.output)
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(self, "Check job settings", readable_text(exc))
            return
        if not self.confirm_job():
            return
        self.progress = Progress()
        self.stopping = False
        self.closing = False
        self.started = monotonic()
        self.show_mode("running")
        self.tick()
        self.timer.start(40)
        self.process.start(sys.executable, ["-u", "-m", "segmentwright.cli", *args])

    def read_log(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode("utf-8", "replace").rstrip()
            self.progress.read(line)

    def clock(self):
        seconds = int(self.orbit.elapsed)
        return f"{seconds // 60:02}:{seconds % 60:02}"

    def tick(self):
        p = self.progress
        self.orbit.elapsed = monotonic() - self.started
        self.orbit.fraction = p.done / p.total if p.total else None
        self.orbit.update()
        if p.stage:
            stage = p.stage
            suffix = ""
            if p.total:
                suffix = f"   ·   {p.done}/{p.total}   ·   {self.clock()}"
            metrics = self.hint.fontMetrics()
            width = 330 - metrics.horizontalAdvance(suffix)
            self.hint.setText(metrics.elidedText(stage, Qt.ElideRight, width) + suffix)

    def stop(self):
        if self.stopping:
            return
        self.stopping = True
        self.cancel.setText("Stopping…")
        self.cancel.setEnabled(False)
        self.interrupt_if_stopping()

    def interrupt_if_stopping(self):
        if self.stopping and self.process.state() == QProcess.Running:
            self.interrupt(signal.SIGINT)
            self.kill_timer.start(15000)

    def interrupt(self, sig):
        # The CLI has its own session. SIGINT lets it reap isolated ASR workers.
        pid = self.process.processId()
        if pid:
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.progress.failure = self.process.errorString()
            self.finished(1)

    def finished(self, code, status=QProcess.NormalExit):
        self.timer.stop()
        self.kill_timer.stop()
        self.read_log()
        tail = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        for line in tail.splitlines():
            self.progress.read(line)
        if self.closing:
            self.close()
        elif code == 0 and status == QProcess.NormalExit and self.output.is_file():
            self.show_mode("done")
        elif self.stopping:
            self.show_mode("ready")
        else:
            if code == 0 and status == QProcess.NormalExit:
                self.progress.failure = "The output file is missing. Check the destination."
            self.show_mode("error")

    def failure_details(self):
        p = self.progress
        message = p.failure or "The job stopped unexpectedly. Check the model and media file."
        stage = p.stage
        if "API key not found" in message or "Gemini env file not found" in message:
            message = (
                "API key not found. Open Settings → Transcription → API access, "
                "choose a key file and select Check key."
            )
        elif "CUDA" in message and "--device cpu" in message:
            message = "CUDA is unavailable. Choose CPU in Settings → Processing → Device."
        elif message.startswith("TranscriptChunksError: "):
            stage = stage or "Import transcript"
            message = message.removeprefix("TranscriptChunksError: ")
            message += "\nCheck the JSON or choose another file in Settings → Transcription."
        return "\n\n".join(filter(None, (stage, readable_text(message))))

    def show_details(self):
        box = QMessageBox(self)
        box.setWindowTitle("Job details")
        box.setTextFormat(Qt.PlainText)
        p = self.progress
        if self.mode == "error":
            box.setText("Could not process " + self.media.name)
            details = self.failure_details()
        else:
            box.setText(self.output.name if self.mode == "done" else self.media.name)
            details = f"{self.choices.model_name}  ·  {self.clock()}\n"
            if self.mode == "done":
                details += f"{p.result}\n{self.output}"
                if p.cue_count == 0:
                    details += "\n\nNo subtitles were generated. Check the audio and transcript."
            else:
                details += p.stage or "Starting…"
        if p.warnings:
            warnings = [readable_text(w) for w in p.warnings]
            details += "\n\n" + format_count(p.warning_count, "warning")
            if len(warnings) > 2:
                omitted = p.warning_count - len(warnings)
                if omitted:
                    warnings.insert(-1, f"… {format_count(omitted, 'warning')} omitted …")
                box.setDetailedText("\n".join(warnings))
                warnings = [warnings[0], warnings[-1]]
            details += "\n" + "\n".join(warnings)
        box.setInformativeText(details)
        box.exec()

    def closeEvent(self, event):
        if self.process.state() != QProcess.NotRunning:
            event.ignore()
            if self.closing:
                return
            answer = QMessageBox.question(
                self,
                "Segmentwright",
                "Stop this job and close the window?",
            )
            if answer == QMessageBox.Yes:
                if self.process.state() == QProcess.NotRunning:
                    event.accept()
                else:
                    self.closing = True
                    self.stop()


def run(media: Path | None) -> int:
    QLocale.setDefault(QLocale(QLocale.English))
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Segmentwright")
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(["Inter", "Sans Serif"])
    app.setFont(font)
    window = Window(QSettings("Segmentwright", "Desktop"))
    app.setWindowIcon(window.windowIcon())
    window.show()
    if media:
        window.select(media.expanduser())
    return app.exec()
