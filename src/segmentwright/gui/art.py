"""Small, resolution-independent window controls and progress indicator."""

from dataclasses import dataclass
from math import cos, sin, tau
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QAbstractButton

INK = "#132036"
GOLD = "#ffe080"
AMBER = "#ffad4e"
HIGHLIGHT = "#ffc564"

PRIMARY_BUTTON = f"""
    QPushButton#primary {{
        color: {INK}; font-weight: 600;
        background: qlineargradient(x1: 0.2, y1: 0, x2: 0.72, y2: 1,
            stop: 0 {GOLD}, stop: 1 {AMBER});
    }}
    QPushButton#primary:hover {{ background: {HIGHLIGHT}; }}
    QPushButton#primary:pressed {{ background: {AMBER}; }}
"""


@dataclass(frozen=True)
class Theme:
    background: str
    text: str
    muted: str
    hover: str
    rule: str
    accent: str
    signal: str
    error: str

    def palette(self) -> QPalette:
        palette = QPalette()
        for role, color in (
            (QPalette.Window, self.background),
            (QPalette.WindowText, self.text),
            (QPalette.Text, self.text),
            (QPalette.Base, self.background),
            (QPalette.Button, self.hover),
            (QPalette.ButtonText, self.text),
            (QPalette.PlaceholderText, self.muted),
            (QPalette.Highlight, HIGHLIGHT),
            (QPalette.HighlightedText, INK),
            (QPalette.Accent, self.accent),
            (QPalette.ToolTipBase, self.background),
            (QPalette.ToolTipText, self.text),
        ):
            palette.setColor(role, QColor(color))
        return palette


LIGHT = Theme(
    background="#fffcf6",
    text=INK,
    muted="#5e6878",
    hover="#f6f0e5",
    rule="#dedbd3",
    accent="#8b4d06",
    signal="#c2730c",
    error="#ad3833",
)
DARK = Theme(
    background=INK,
    text="#fffaf0",
    muted="#afbdcf",
    hover="#202f46",
    rule="#394a61",
    accent=HIGHLIGHT,
    signal=HIGHLIGHT,
    error="#ffafa9",
)


def app_icon(*, small=False) -> QIcon:
    name = "segmentwright-small.svg" if small else "segmentwright.svg"
    return QIcon(str(Path(__file__).with_name(name)))


def pen(color, width):
    return QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


def icon(name: str, color: str) -> QIcon:
    image = QPixmap(72, 72)
    image.fill(Qt.transparent)
    with QPainter(image) as p:
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(3, 3)
        p.setPen(pen(color, 1.7))
        if name == "settings":
            for x, y in [(9, 7), (15, 17)]:
                p.drawLine(QPointF(2, y), QPointF(x - 3, y))
                p.drawLine(QPointF(x + 3, y), QPointF(22, y))
                p.drawEllipse(QPointF(x, y), 2.7, 2.7)
        elif name == "minimize":
            p.drawLine(4, 12, 20, 12)
        elif name == "close":
            p.drawLine(5, 5, 19, 19)
            p.drawLine(5, 19, 19, 5)
        elif name == "down":
            p.drawPolyline(QPolygonF([QPointF(5, 9), QPointF(12, 16), QPointF(19, 9)]))
        elif name == "arrow":
            p.drawLine(2, 12, 22, 12)
            p.drawPolyline(QPolygonF([QPointF(16, 6), QPointF(22, 12), QPointF(16, 18)]))
        elif name == "folder":
            path = [(2, 5), (9, 5), (12, 8), (22, 8), (22, 20), (2, 20)]
            p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in path]))
        elif name == "stop":
            p.drawRoundedRect(QRectF(4, 4, 16, 16), 3, 3)
        elif name == "info":
            p.drawEllipse(QPointF(12, 12), 9, 9)
            p.drawLine(12, 11, 12, 16)
            p.drawPoint(12, 8)
    return QIcon(image)


class Orbit(QAbstractButton):
    """One central target for opening media and viewing job progress."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(362, 192)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover)
        self.theme = LIGHT
        self.mode = "idle"
        self.dragging = False
        self.fraction = None
        self.elapsed = 0

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.translate(self.width() / 2, self.height() / 2)
            theme = self.theme
            active = self.dragging or self.underMouse() or self.hasFocus()
            if self.mode == "idle" or self.dragging:
                self._open_media(p, active)
            elif self.mode == "ready":
                for i, height in enumerate([4, 9, 6, 17, 11, 23, 31, 16, 8, 19, 10, 6, 3]):
                    p.setPen(pen(theme.signal if active or i == 6 else theme.text, 3.4))
                    x = (i - 6) * 7
                    p.drawLine(x, -height, x, height)
            elif self.mode == "running":
                self._progress(p)
            elif self.mode == "done":
                p.setPen(pen(theme.signal, 3.5))
                p.drawPolyline(QPolygonF([QPointF(-24, -1), QPointF(-7, 16), QPointF(25, -17)]))
            else:
                p.setPen(pen(theme.error, 2.5))
                p.drawEllipse(QPointF(0, 0), 26, 26)
                p.drawLine(0, -12, 0, 4)
                p.drawPoint(0, 12)

    def _open_media(self, p, active):
        center = QPointF(0, -18)
        if active:
            p.setPen(pen(self.theme.signal, 1.5))
            p.drawEllipse(center, 43, 43)
        fill = QLinearGradient(-23, -56, 17, 20)
        fill.setColorAt(0, QColor(GOLD))
        fill.setColorAt(1, QColor(AMBER))
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawEllipse(center, 38, 38)
        p.setPen(pen(INK, 2.6))
        p.drawLine(-16, -18, 16, -18)
        p.drawLine(0, -34, 0, -2)
        p.setPen(QColor(self.theme.accent if active else self.theme.text))
        p.drawText(QRectF(-175, 32, 350, 26), Qt.AlignCenter, self.text())

    def _progress(self, p):
        theme = self.theme
        bounds = QRectF(-78, -78, 156, 156)
        p.setPen(pen(theme.rule, 1.5))
        p.drawEllipse(bounds)
        start = 0 if self.fraction is not None else self.elapsed / 3 % 1
        arc = self.fraction if self.fraction is not None else 0.19
        p.setPen(pen(theme.signal, 2.25))
        p.drawArc(bounds, round((0.25 - start) * 5760), -round(arc * 5760))
        angle = tau * (start + arc)
        dot = QPointF(78 * sin(angle), -78 * cos(angle))
        glow = QColor(theme.signal)
        halo = QRadialGradient(dot, 17)
        glow.setAlphaF(0.38)
        halo.setColorAt(0, glow)
        glow.setAlphaF(0)
        halo.setColorAt(1, glow)
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        p.drawEllipse(dot, 17, 17)
        p.setBrush(QColor(theme.signal))
        p.drawEllipse(dot, 4.5, 4.5)

        p.setPen(QColor(theme.text))
        font = self.font()
        font.setWeight(QFont.Light)
        if self.fraction is None:
            font.setPixelSize(32)
            p.setFont(font)
            secs = int(self.elapsed)
            p.drawText(bounds, Qt.AlignCenter, f"{secs // 60:02}:{secs % 60:02}")
        else:
            font.setPixelSize(46)
            p.setFont(font)
            number = f"{self.fraction * 100:.0f}"
            x = (p.fontMetrics().horizontalAdvance(number) - 20) / 2
            p.drawText(QRectF(-78, -78, x + 78, 156), Qt.AlignVCenter | Qt.AlignRight, number)
            font.setPixelSize(17)
            font.setWeight(QFont.Normal)
            p.setFont(font)
            p.setPen(QColor(theme.muted))
            p.drawText(QPointF(x + 4, 16), "%")
