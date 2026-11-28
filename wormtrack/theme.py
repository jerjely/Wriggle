"""Wriggle look: light Fusion palette, navy chrome, rounded cards (same family as SURF),
plus the logo and a start-up splash."""
import math
import os, sys
from PySide6 import QtCore, QtGui, QtWidgets

BG, CARD, TEXT, MUTED, LINE = '#f4f6fa', '#ffffff', '#0f1a2e', '#56637a', '#dde3ec'
NAVY, NAVY_2, NAVY_3 = '#0f1a2e', '#16233b', '#22304a'
ROSE, ROSE_DARK, MINT = '#e0527f', '#b93a66', '#8feac4'


def logo_path(size, phase=0.4, stretch=1.0):
    """The worm: one smooth wriggle across the tile. phase moves the wave along the body and
    stretch makes the body a little longer or shorter (the splash animates both)."""
    p = QtGui.QPainterPath()
    n = 60
    half = 0.33 * stretch
    for k in range(n + 1):
        t = k / n
        x = (0.5 - half + 2 * half * t) * size
        y = (0.5 + 0.21 / stretch * math.sin(2 * math.pi * 1.25 * t + phase) * (0.55 + 0.45 * t)) * size
        p.moveTo(x, y) if k == 0 else p.lineTo(x, y)
    return p


def draw_logo(q, size, phase=0.4, stretch=1.0):
    """Paints the logo tile with the worm at the given moment of its wriggle, at (0, 0)."""
    q.setPen(QtCore.Qt.NoPen)
    q.setBrush(QtGui.QColor(NAVY))
    q.drawRoundedRect(QtCore.QRectF(0, 0, size, size), 0.22 * size, 0.22 * size)
    path = logo_path(size, phase, stretch)
    g = QtGui.QLinearGradient(0.15 * size, 0, 0.85 * size, 0)
    g.setColorAt(0, QtGui.QColor(MINT))
    g.setColorAt(1, QtGui.QColor(ROSE))
    q.setBrush(QtCore.Qt.NoBrush)
    q.setPen(QtGui.QPen(QtGui.QBrush(g), 0.135 * size, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
    q.drawPath(path)
    end = path.pointAtPercent(1.0)                    # the head: a small light dot
    q.setPen(QtCore.Qt.NoPen)
    q.setBrush(QtGui.QColor('#ffffff'))
    q.drawEllipse(end + QtCore.QPointF(-0.012 * size, -0.02 * size), 0.022 * size, 0.022 * size)


RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resources')


def logo_pixmap(size=256):
    """The app icon (resources/icon_*.png); drawn here if the file is missing."""
    fn = os.path.join(RES, 'icon_512.png' if size > 256 else 'icon_256.png')
    if os.path.exists(fn):
        pm = QtGui.QPixmap(fn)
        if not pm.isNull():
            return pm.scaled(size, size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    q = QtGui.QPainter(pm)
    q.setRenderHint(QtGui.QPainter.Antialiasing)
    q.setPen(QtCore.Qt.NoPen)
    q.setBrush(QtGui.QColor(NAVY))
    q.drawRoundedRect(QtCore.QRectF(0, 0, size, size), 0.22 * size, 0.22 * size)
    path = logo_path(size)
    g = QtGui.QLinearGradient(0.15 * size, 0, 0.85 * size, 0)
    g.setColorAt(0, QtGui.QColor(MINT))
    g.setColorAt(1, QtGui.QColor(ROSE))
    q.setBrush(QtCore.Qt.NoBrush)
    q.setPen(QtGui.QPen(QtGui.QBrush(g), 0.135 * size, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
    q.drawPath(path)
    end = path.pointAtPercent(1.0)                    # the head: a small light dot
    q.setPen(QtCore.Qt.NoPen)
    q.setBrush(QtGui.QColor('#ffffff'))
    q.drawEllipse(end + QtCore.QPointF(-0.012 * size, -0.02 * size), 0.022 * size, 0.022 * size)
    q.end()
    return pm


def logo_svg(size=256):
    pts = []
    n = 60
    for k in range(n + 1):
        t = k / n
        x = (0.17 + 0.66 * t) * size
        y = (0.5 + 0.21 * math.sin(2 * math.pi * 1.25 * t + 0.4) * (0.55 + 0.45 * t)) * size
        pts.append(f'{x:.1f},{y:.1f}')
    ex, ey = pts[-1].split(',')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">'
            f'<defs><linearGradient id="g" x1="0.15" x2="0.85" y1="0" y2="0"><stop offset="0" stop-color="{MINT}"/>'
            f'<stop offset="1" stop-color="{ROSE}"/></linearGradient></defs>'
            f'<rect width="{size}" height="{size}" rx="{0.22 * size:.0f}" fill="{NAVY}"/>'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="url(#g)" stroke-width="{0.135 * size:.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{float(ex) - 0.012 * size:.1f}" cy="{float(ey) - 0.02 * size:.1f}" r="{0.022 * size:.1f}" fill="#fff"/></svg>')


def app_icon():
    ic = QtGui.QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(logo_pixmap(s))
    return ic


class Splash(QtWidgets.QWidget):
    def __init__(self, name, tagline, version=''):
        super().__init__(None, QtCore.Qt.SplashScreen | QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.name, self.tagline, self.version, self.msg = name, tagline, version, 'Starting…'
        self.resize(520, 230)
        scr = QtGui.QGuiApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.move(g.center().x() - 260, g.center().y() - 115)
        self._t0 = QtCore.QElapsedTimer()
        self._t0.start()
        self._timer = QtCore.QTimer(self)          # the worm in the logo wriggles while this is shown
        self._timer.timeout.connect(self.update)
        self._timer.start(33)

    def step(self, msg):
        self.msg = msg
        self.repaint()
        QtWidgets.QApplication.processEvents()

    def play(self, ms):
        """Lets the worm wriggle for a moment (the window is built in one go, during which
        nothing can move, so the splash gets a little time of its own before and after)."""
        t = QtCore.QElapsedTimer()
        t.start()
        while t.elapsed() < ms:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 20)
            QtCore.QThread.msleep(5)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        g = QtGui.QLinearGradient(r.topLeft(), r.bottomRight())
        g.setColorAt(0, QtGui.QColor(NAVY_2)); g.setColorAt(1, QtGui.QColor(NAVY))
        p.setPen(QtGui.QPen(QtGui.QColor(NAVY_3), 1)); p.setBrush(g)
        p.drawRoundedRect(r, 14, 14)
        s = self._t0.elapsed() / 1000.0             # the wave runs towards the head, and the body
        p.save()                                    # stretches and shortens a little as it goes
        p.translate(34, 40)
        draw_logo(p, 130, phase=0.4 - 2 * math.pi * 1.1 * s, stretch=1.0 + 0.06 * math.sin(2 * math.pi * 0.55 * s))
        p.restore()
        f = QtGui.QFont(self.font()); f.setPixelSize(40); f.setBold(True)
        p.setFont(f); p.setPen(QtGui.QColor('#ffffff'))
        p.drawText(QtCore.QRectF(190, 48, 320, 50), QtCore.Qt.AlignLeft, self.name)
        f.setPixelSize(14); f.setBold(False); p.setFont(f); p.setPen(QtGui.QColor(MINT))
        p.drawText(QtCore.QRectF(192, 100, 320, 40), QtCore.Qt.AlignLeft | QtCore.Qt.TextWordWrap, self.tagline)
        f.setPixelSize(12); p.setFont(f); p.setPen(QtGui.QColor('#9fb3cc'))
        p.drawText(QtCore.QRectF(192, 146, 320, 20), QtCore.Qt.AlignLeft, self.version)
        p.setPen(QtGui.QColor('#c9d6e6'))
        p.drawText(QtCore.QRectF(34, 190, 450, 20), QtCore.Qt.AlignLeft, self.msg)
        p.end()


def apply_theme(app):
    if getattr(app, '_wriggle_themed', False):
        return
    app._wriggle_themed = True
    app.setStyle('Fusion')
    pal, c, P = QtGui.QPalette(), QtGui.QColor, QtGui.QPalette
    for role, col in ((P.Window, BG), (P.WindowText, TEXT), (P.Base, CARD), (P.AlternateBase, '#f6f8fb'),
                      (P.Text, TEXT), (P.Button, '#ffffff'), (P.ButtonText, TEXT), (P.ToolTipBase, NAVY),
                      (P.ToolTipText, '#ffffff'), (P.Highlight, ROSE), (P.HighlightedText, '#ffffff'),
                      (P.Link, '#1769aa'), (P.PlaceholderText, '#94a1b2')):
        pal.setColor(role, c(col))
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, c('#9aa6b5'))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    app.setWindowIcon(app_icon())


STYLE = f"""
QToolTip {{ background: {NAVY}; color: white; border: none; padding: 6px 8px; border-radius: 4px; }}
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}
QScrollArea {{ border: none; }}

QTabWidget::pane {{ border: 1px solid {LINE}; border-radius: 8px; background: {BG}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 20px; margin-right: 2px;
               border: none; border-bottom: 3px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 3px solid {ROSE}; }}

QGroupBox {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 8px; margin-top: 18px;
            padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 6px; top: 0px;
                   padding: 0 4px; color: {TEXT}; font-weight: 700; }}

QPushButton {{ background: #ffffff; color: {TEXT}; border: 1px solid #c9d2df; border-radius: 6px;
              padding: 5px 12px; }}
QPushButton:hover {{ border-color: {ROSE}; background: #fff5f8; }}
QPushButton:pressed {{ background: #fde6ee; }}
QPushButton:checked {{ background: {ROSE}; color: white; border-color: {ROSE_DARK}; }}
QPushButton:disabled {{ color: #9aa6b5; background: #f3f5f8; border-color: {LINE}; }}
QPushButton[primary="true"] {{ background: {NAVY}; color: white; border-color: {NAVY}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {NAVY_3}; border-color: {NAVY_3}; }}
QPushButton[primary="true"]:disabled {{ background: #aab4c3; border-color: #aab4c3; color: #eef1f5; }}

QLineEdit {{ background: white; border: 1px solid #c9d2df; border-radius: 5px; padding: 3px 6px; }}
QLineEdit:focus {{ border-color: {ROSE}; }}
QSpinBox, QDoubleSpinBox, QComboBox {{ min-height: 22px; }}
QComboBox QAbstractItemView {{ background: white; border: 1px solid {LINE}; selection-background-color: #fde6ee;
              selection-color: {TEXT}; }}

QTableWidget {{ background: white; border: 1px solid {LINE}; border-radius: 6px; gridline-color: #eef1f5; }}
QHeaderView::section {{ background: #eef2f8; color: {TEXT}; border: none; border-right: 1px solid {LINE};
              border-bottom: 1px solid {LINE}; padding: 5px 6px; font-weight: 600; }}
QTableWidget::item:selected {{ background: #fde6ee; color: {TEXT}; }}

QProgressBar {{ background: #e8edf4; border: none; border-radius: 4px; height: 8px; text-align: center;
               color: transparent; }}
QProgressBar::chunk {{ border-radius: 4px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
               stop:0 {MINT}, stop:1 {ROSE}); }}
QSlider::groove:horizontal {{ height: 4px; background: #d5dce7; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ROSE}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px; background: white;
               border: 2px solid {ROSE}; }}
QCheckBox {{ spacing: 6px; }}
QStatusBar {{ background: {NAVY}; color: #e8eef6; }}
QStatusBar QLabel {{ color: #e8eef6; }}
QSplitter::handle {{ background: {BG}; }}
QLabel#appname {{ color: {TEXT}; font-size: 15px; font-weight: 800; }}
QLabel#hint {{ color: {MUTED}; }}
"""
