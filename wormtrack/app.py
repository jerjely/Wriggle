"""Wriggle — GUI for tracking a single self-overlapping worm in a dish video.

Workflow: Open video -> (background is built) -> "Draw the body here" (head to tail) on any
frame -> "Track" -> review with the slider ->
fix identity swaps with "Swap head/tail from here" or re-initialise with
"Re-track from here" -> set the analysis range -> export CSV.
"""
import json
import os
import sys
import time
import traceback
import warnings

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .tracker import measure_activity
from .tracker import Tracker
from .wormseg import SCALE
from . import metrics as MX
from .results import ResultsTab, CompareTab
from . import theme
from . import __version__
from .export import write_overlay

pg.setConfigOptions(imageAxisOrder='row-major', antialias=True, background='w', foreground=theme.TEXT)
HEAD_C, TAIL_C, CEN_C = (220, 40, 40), (30, 160, 60), (110, 110, 110)
APP_NAME = 'Wriggle'
APP_TAGLINE = 'Tracking and behaviour analysis of a single worm'
APP_VERSION = __version__
APP_URL = 'https://github.com/jerjely/Wriggle'


# ----------------------------------------------------------------------------------------
# background workers
# ----------------------------------------------------------------------------------------
class LabelMouse(QtCore.QObject):
    """Takes over the mouse on the video view while labelling: left press-drag-release
    draws a stroke (a press and release on the spot is a click), right button undoes.
    The wheel still zooms."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.down = False
        self.space = False

    def _keys(self, ev, pressed):
        """Labelling keys, caught for the whole window so that they work wherever the
        keyboard focus is (and Space/Enter do not press a focused button)."""
        w, k = self.win, ev.key()
        if k == QtCore.Qt.Key_Space:
            if not ev.isAutoRepeat():
                self.space = pressed and not self.down
                vp = w.glw.viewport()
                vp.setCursor(QtCore.Qt.OpenHandCursor) if self.space else vp.unsetCursor()
            return True
        if k in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter, QtCore.Qt.Key_Backspace, QtCore.Qt.Key_S):
            if pressed and not ev.isAutoRepeat():
                if k == QtCore.Qt.Key_Backspace:
                    w._lab_undo()
                elif k == QtCore.Qt.Key_S:
                    w._lab_skip()
                else:
                    w._lab_done()
            return True
        return False

    def eventFilter(self, obj, ev):
        w = self.win
        if w.validating and not w.labelling:
            # validation: Space held pans the view (it used to start the video); clicks are
            # left to the window, which ignores them while Space is held
            t = ev.type()
            if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and ev.key() == QtCore.Qt.Key_Space:
                if QtWidgets.QApplication.activeWindow() is not w:
                    return False
                if not ev.isAutoRepeat():
                    self.space = t == QtCore.QEvent.KeyPress
                    vp = w.glw.viewport()
                    vp.setCursor(QtCore.Qt.OpenHandCursor) if self.space else vp.unsetCursor()
                return True
            if t == QtCore.QEvent.ShortcutOverride and ev.key() == QtCore.Qt.Key_Space:
                return False
            return False
        if not w.labelling:
            if self.space:
                self.space = False
                w.glw.viewport().unsetCursor()
            return False
        t = ev.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease, QtCore.QEvent.ShortcutOverride):
            if QtWidgets.QApplication.activeWindow() is not w:
                return False
            if t == QtCore.QEvent.ShortcutOverride:
                return False
            return self._keys(ev, t == QtCore.QEvent.KeyPress)
        if obj is not w.glw.viewport():
            return False
        if self.space and not self.down:
            return False                       # Space held: the view pans as usual
        if t == QtCore.QEvent.MouseButtonPress:
            if ev.button() == QtCore.Qt.LeftButton:
                self.down = True
                w._lab_mouse('press', ev.position())
            elif ev.button() == QtCore.Qt.RightButton:
                w._lab_undo()
            return True
        if t == QtCore.QEvent.MouseMove and self.down:
            w._lab_mouse('move', ev.position())
            return True
        if t == QtCore.QEvent.MouseButtonRelease:
            if ev.button() == QtCore.Qt.LeftButton and self.down:
                self.down = False
                w._lab_mouse('release', ev.position())
            return True
        if t == QtCore.QEvent.MouseButtonDblClick:
            return True
        return False


def snap_stroke(S, dt, R):
    """Pull a drawn stroke (N, 2 in tracker px) to the centre of the body, but only where
    the body is clearly a single strand: the body measured straight across the stroke must
    be no wider than about one body width. Where two parts lie side by side or overlap
    (wider), at the first and last point, and outside the body, points stay as drawn.
    dt = distance transform of the body mask, R = body radius."""
    from scipy.ndimage import map_coordinates
    S = np.asarray(S, float)
    if len(S) < 3:
        return S
    t = np.gradient(S, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.c_[-t[:, 1], t[:, 0]]
    reach = 3.0 * R
    offs = np.arange(-reach, reach + 0.01, 0.5)
    mid = len(offs) // 2
    P = S[:, None, :] + offs[None, :, None] * n[:, None, :]
    inside = map_coordinates((dt > 0).astype(float), [P[..., 1], P[..., 0]], order=1,
                             mode='constant') > 0.5
    out = S.copy()
    shift = np.zeros(len(S))
    ok = np.zeros(len(S), bool)
    for i in range(1, len(S) - 1):
        row = inside[i]
        if not row[mid]:
            continue
        lo = mid
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(offs) - 1 and row[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(offs) - 1:          # body continues beyond the search range
            continue
        if offs[hi] - offs[lo] > 2.5 * R:           # wider than one strand
            continue
        shift[i] = np.clip(0.5 * (offs[lo] + offs[hi]), -R, R)
        ok[i] = True
    # a point is only moved if its neighbours are single-strand too (no kink at a contact)
    grow = np.convolve((~ok).astype(float), np.ones(7), 'same') > 0
    ok &= ~grow
    out[ok] += shift[ok, None] * n[ok]
    return out


class BgWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(str)

    def __init__(self, tracker):
        super().__init__()
        self.tr = tracker

    def run(self):
        try:
            self.tr.build_background(progress=lambda k, n: self.progress.emit(k, n))
            self.done.emit('')
        except Exception:
            self.done.emit(traceback.format_exc())


class EndStateWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(str)

    def __init__(self, tracker):
        super().__init__()
        self.tr = tracker
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self.tr.compute_end_states(lambda: self._stop,
                                       lambda k, n: self.progress.emit(k, n))
            self.done.emit('')
        except Exception:
            self.done.emit(traceback.format_exc())


class TrackWorker(QtCore.QThread):
    progress = QtCore.Signal(int, float, object, object, object)
    done = QtCore.Signal(int, str)

    def __init__(self, tracker, start, stop):
        super().__init__()
        self.tr, self.start_f, self.stop_f = tracker, start, stop
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            last = self.tr.track(self.start_f, self.stop_f, lambda: self._stop,
                                 lambda *a: self.progress.emit(*a))
            self.done.emit(last, '')
        except Exception:
            self.done.emit(-1, traceback.format_exc())


class ExportVideoWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(str)

    def __init__(self, path, CL, fps, size, f0, f1, fn):
        super().__init__()
        self.a = (path, CL, fps, size, f0, f1, fn)
        self.out = fn

    def run(self):
        path, CL, fps, size, f0, f1, fn = self.a
        try:
            self.out = write_overlay(path, CL, fps, size, f0, f1, fn,
                                     progress=lambda k, n: self.progress.emit(k, n))
            self.done.emit('')
        except Exception:
            self.done.emit(traceback.format_exc())


class ActivityWorker(QtCore.QThread):
    """Measures activity for a project that was tracked before this measure existed."""
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object, str)

    def __init__(self, job):
        super().__init__()
        self.job, self._stop = job, False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            ac = measure_activity(self.job, progress=lambda i, n: self.progress.emit(i, n),
                                  stop_flag=lambda: self._stop)
            self.done.emit(None if self._stop else ac, '')
        except Exception:
            self.done.emit(None, traceback.format_exc())


TRAIN_DIR = os.path.join(os.path.expanduser('~'), 'Wriggle', 'training')
TRAINED_NET = os.path.join(os.path.expanduser('~'), 'Wriggle', 'wormnet_trained.pt')


def training_device():
    """What PyTorch can train on here: 'cuda' (NVIDIA card), 'mps' (Apple silicon), 'cpu', or
    None without PyTorch."""
    try:
        from wormnet.devcheck import pick_device
        return pick_device(training=True)       # the GPU only if it matches the CPU
    except Exception:
        return None


class PackWorker(QtCore.QThread):
    """Builds the training pack of one project (the same pack as Export for Google Colab)."""
    note = QtCore.Signal(str)
    done = QtCore.Signal(str, str)           # pack file, error

    def __init__(self, project, video, dest):
        super().__init__()
        self.a = (project, video, dest)

    def run(self):
        project, video, dest = self.a
        try:
            from wormnet import data as WD
            os.makedirs(dest, exist_ok=True)
            scale = 2
            src = WD.Source(project, video, scale, log=lambda *a: None)
            fn = os.path.join(dest, os.path.splitext(os.path.basename(project))[0] + f'_pack_s{scale}.npz')
            WD.make_pack(src, fn, (1152 // scale) // 16 * 16, 600, log=lambda *a: self.note.emit(
                'Building the training pack: ' + ' '.join(str(x) for x in a)))
            self.done.emit(fn, '')
        except Exception:
            self.done.emit('', traceback.format_exc())


VIDEO_EXTS = ('.avi', '.mp4', '.mov', '.mkv', '.m4v', '.mpg', '.mpeg', '.wmv')


def find_video_for(project):
    """The video of a project: the path stored in it, or else a video next to the project with the
    same name (or the only video in that folder) - for projects moved from where they were made."""
    try:
        stored = str(np.load(project, allow_pickle=True)['video'])
    except Exception:
        stored = ''
    if stored and os.path.exists(stored):
        return stored
    folder = os.path.dirname(os.path.abspath(project))
    base = os.path.basename(project)[:-len('_wormtrack.npz')] if project.endswith('_wormtrack.npz') else ''
    vids = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(VIDEO_EXTS) and not f.startswith('.')]
    names = [base, os.path.splitext(os.path.basename(stored))[0] if stored else '']
    for f in vids:
        if os.path.splitext(f)[0] in [n for n in names if n]:
            return os.path.join(folder, f)
    return os.path.join(folder, vids[0]) if len(vids) == 1 else ''


def project_labels(project):
    """(number of drawn bodies, tracked to the end) of a project file, without opening its video."""
    D = np.load(project, allow_pickle=True)
    n = len(D['lab_frames']) if 'lab_frames' in D.files else 0
    have = np.isfinite(D['CL'][:, 0, 0])
    tracked = bool(have.any()) and bool(have[int(np.argmax(have)):].all()) and have.sum() >= 200
    return n, tracked


class FolderPackWorker(QtCore.QThread):
    """Builds the training packs of every labelled project in a folder and its sub-folders, so
    that local training uses all of them. Packs that are already there and newer than their
    project are kept; packs found in the folder (e.g. made for Google Colab) are copied in."""
    note = QtCore.Signal(str)
    done = QtCore.Signal(str, str)           # report, error

    def __init__(self, folder, dest):
        super().__init__()
        self.a = (folder, dest)
        self.stop = False

    def run(self):
        import shutil
        from .results import find_projects
        folder, dest = self.a
        try:
            from wormnet import data as WD
            os.makedirs(dest, exist_ok=True)
            built, kept, copied, skipped, failed = [], [], [], [], []
            seen = set()
            projects = [p for p, _ in find_projects([folder])]
            # the project with the most drawn bodies wins when the same name is found twice
            info = []
            for p in projects:
                try:
                    n, tracked = project_labels(p)
                except Exception as e:
                    failed.append(f'{os.path.basename(p)}: {e}')
                    continue
                info.append((n, tracked, p))
            info.sort(key=lambda t: -t[0])
            for k, (n, tracked, p) in enumerate(info):
                if self.stop:
                    break
                name = os.path.splitext(os.path.basename(p))[0]
                if name in seen:
                    continue
                if n < 8 or not tracked:
                    skipped.append(f'{name}: ' + (f'{n} drawn bodies (needs 8)' if n < 8 else 'not tracked to the end'))
                    continue
                seen.add(name)
                fn = os.path.join(dest, name + '_pack_s2.npz')
                if os.path.exists(fn) and os.path.getmtime(fn) >= os.path.getmtime(p):
                    kept.append(name)
                    continue
                video = find_video_for(p)
                if not video:
                    failed.append(f'{name}: video not found (put it next to the project)')
                    continue
                self.note.emit(f'Building training pack {k + 1}/{len(info)}: {name}…')
                try:
                    src = WD.Source(p, video, 2, log=lambda *a: None)
                    WD.make_pack(src, fn, (1152 // 2) // 16 * 16, 600, log=lambda *a: self.note.emit(
                        f'Pack {k + 1}/{len(info)} ({name}): ' + ' '.join(str(x) for x in a)))
                    built.append(name)
                except Exception as e:
                    failed.append(f'{name}: {e}')
            # packs lying in the folder already (e.g. the ones made for Google Colab)
            for root, subs, files in os.walk(folder):
                subs[:] = [x for x in subs if not x.startswith('.')]
                for f in files:
                    if not (f.endswith('_pack_s2.npz') and not f.startswith('.')):
                        continue
                    name = f[:-len('_pack_s2.npz')]
                    dst = os.path.join(dest, f)
                    if name in seen or (os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(os.path.join(root, f))):
                        continue
                    try:
                        np.load(os.path.join(root, f)).files
                    except Exception:
                        failed.append(f'{f}: not a readable training pack')
                        continue
                    shutil.copy2(os.path.join(root, f), dst)
                    seen.add(name)
                    copied.append(name)
            lines = []
            if built:
                lines.append(f'Built: {len(built)} ({", ".join(built)})')
            if kept:
                lines.append(f'Already there and up to date: {len(kept)} ({", ".join(kept)})')
            if copied:
                lines.append(f'Copied packs found in the folder: {len(copied)} ({", ".join(copied)})')
            if skipped:
                lines.append('Not used:\n  ' + '\n  '.join(skipped))
            if failed:
                lines.append('Problems:\n  ' + '\n  '.join(failed))
            if self.stop:
                lines.append('Stopped before the end.')
            if not lines:
                lines.append('No Wriggle projects (*_wormtrack.npz) found in that folder.')
            self.done.emit('\n\n'.join(lines), '')
        except Exception:
            self.done.emit('', traceback.format_exc())


class ColabExportWorker(QtCore.QThread):
    """Copies everything a Colab run needs into one folder (and builds the training pack when
    the project has hand labels)."""
    note = QtCore.Signal(str)
    done = QtCore.Signal(str, str)           # report, error

    def __init__(self, dest, project, video, nets, pack):
        super().__init__()
        self.a = (dest, project, video, nets, pack)

    def run(self):
        import shutil
        dest, project, video, nets, pack = self.a
        try:
            os.makedirs(dest, exist_ok=True)
            lines = []

            def put(src, label):
                dst = os.path.join(dest, os.path.basename(src))
                if os.path.abspath(src) == os.path.abspath(dst):
                    lines.append(f'{label}: {os.path.basename(dst)} (already there)')
                    return
                if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src) and label == 'video':
                    lines.append(f'{label}: {os.path.basename(dst)} (already there)')
                    return
                self.note.emit(f'Copying {os.path.basename(src)}…')
                shutil.copy2(src, dst)
                lines.append(f'{label}: {os.path.basename(dst)} ({os.path.getsize(dst) / 1e6:.0f} MB)')
            put(project, 'project')
            put(video, 'video')
            for n in nets:
                put(n, 'network')
            nb = os.path.join(theme.RES, 'Wriggle_Colab.ipynb')
            if os.path.exists(nb):
                put(nb, 'notebook')
            if pack:
                self.note.emit('Building the training pack from your labels (a few minutes)…')
                from wormnet import data as WD
                scale = 2
                src = WD.Source(project, video, scale, log=lambda *a: None)
                fn = os.path.join(dest, os.path.splitext(os.path.basename(project))[0] + f'_pack_s{scale}.npz')
                WD.make_pack(src, fn, (1152 // scale) // 16 * 16, 600, log=lambda *a: self.note.emit(
                    'Building the training pack: ' + ' '.join(str(x) for x in a)))
                lines.append(f'training pack: {os.path.basename(fn)} ({os.path.getsize(fn) / 1e6:.0f} MB)')
            self.done.emit('\n'.join(lines), '')
        except Exception:
            self.done.emit('', traceback.format_exc())


def default_networks(video=None):
    """The networks Wriggle loads by itself: every wormnet*.pt next to the video, else in the
    folder Wriggle in the home folder, else in the app folder, else the one that comes with the app."""
    import glob
    here = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else \
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = ([os.path.dirname(os.path.abspath(video))] if video else []) + \
        [os.path.join(os.path.expanduser('~'), 'Wriggle'), here, theme.RES]
    for d in dirs:
        fns = sorted(f for f in glob.glob(os.path.join(d, 'wormnet*.pt'))
                     if not f.endswith(('_last.pt', '_previous.pt')))      # training leftovers
        if fns:
            return fns
    return []


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 950)
        self.tr = None
        self.viewcap = None
        self._viewpos = -1
        self.cur = 0
        self.M = None
        self.head_click = None
        self.worker = None
        self.validating = False
        self.labelling = False
        self.excl_ranges = []         # stretches left out of the analysis by hand: [first, last] frames
        self.excl_start = None
        self.excl_bands = []
        self.batch = None             # the batch window (batch.py), while one is open
        self.search_bouts = []        # head exploration behavior: [first, last] frames
        self.search_params = dict(MX.SEARCH_DEFAULTS)
        self.search_edited = False    # changed by hand: not detected again by itself
        self.search_start = None
        self.search_items = []
        self.lab_frames = []          # frames with a hand-drawn body (training data)
        self.lab_pts = []             # one (k, 2) array per frame, full-res px, head first
        self.lab_queue = []
        self.lab_cur = []
        self.lab_groups = []          # points added per click / stroke (for undo)
        self._stroke = None
        self._lab_dt = None
        self.lab_frames, self.lab_pts = [], []
        self.val_frames = np.zeros(0, int)
        self.val_head = np.zeros((0, 2))
        self.val_tail = np.zeros((0, 2))
        self.val_queue = []
        self._val_hist = []
        self.val_res = None
        self.project_fn = None
        self._build_ui()
        self._set_enabled(False)
        self.play_timer = QtCore.QTimer(self, timeout=self._play_step)
        self.plot_timer = QtCore.QElapsedTimer()

    # ---- UI construction ---------------------------------------------------------------
    def _build_ui(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        corner = QtWidgets.QWidget()
        cl = QtWidgets.QHBoxLayout(corner)
        cl.setContentsMargins(8, 2, 12, 4)
        lg = QtWidgets.QLabel()
        lg.setPixmap(theme.logo_pixmap(56).scaled(28, 28, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        nm = QtWidgets.QLabel(APP_NAME)
        nm.setObjectName('appname')
        cl.addWidget(lg)
        cl.addWidget(nm)
        self.tabs.setCornerWidget(corner, QtCore.Qt.TopLeftCorner)
        b_about = QtWidgets.QToolButton(text='About')
        b_about.setObjectName('about')
        b_about.setAutoRaise(True)
        b_about.setToolTip(f'{APP_NAME} {APP_VERSION}')
        b_about.clicked.connect(self.show_about)
        from .updater import Updater, make_label
        rc = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(rc)
        rl.setContentsMargins(0, 0, 4, 0)
        rl.setSpacing(2)
        self.lbl_version = make_label()
        rl.addWidget(self.lbl_version)
        rl.addWidget(b_about)
        self.updater = Updater(self, self.lbl_version, APP_VERSION, APP_NAME)
        self.tabs.setCornerWidget(rc, QtCore.Qt.TopRightCorner)
        hm = self.menuBar().addMenu('&Help')
        act = hm.addAction(f'About {APP_NAME}')
        act.setMenuRole(QtGui.QAction.AboutRole)
        act.triggered.connect(self.show_about)
        if sys.platform != 'darwin':
            self.menuBar().hide()              # Windows/Linux: the About button in the tab bar
        self.tabs.addTab(split, 'Tracking')
        self.res_tab = ResultsTab(self)
        self.tabs.addTab(self.res_tab, 'Results')
        self.cmp_tab = CompareTab(self)
        self.tabs.addTab(self.cmp_tab, 'Compare')
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(left)

        # video view
        vw = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(vw)
        vl.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        self.vb = self.glw.addViewBox(lockAspect=True, invertY=True)
        self._lab_filter = LabelMouse(self)
        self.glw.viewport().installEventFilter(self._lab_filter)
        QtWidgets.QApplication.instance().installEventFilter(self._lab_filter)
        self.vb.setMenuEnabled(False)
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.circle_item = QtWidgets.QGraphicsEllipseItem()
        self.circle_item.setPen(pg.mkPen((255, 200, 0), width=1, style=QtCore.Qt.DashLine))
        self.circle_item.setVisible(False)
        self.vb.addItem(self.circle_item)
        self.cont_item = pg.PlotCurveItem(pen=pg.mkPen('w', width=1), connect='finite')
        self.cl_item = pg.PlotCurveItem(pen=pg.mkPen((0, 230, 255), width=2))
        # what the network sees in this frame: its trace of the body and the tips it found
        self.trace_item = pg.ScatterPlotItem(size=4, brush=pg.mkBrush(255, 215, 0), pen=None)
        self.ntip_item = pg.ScatterPlotItem(size=18, symbol='o', brush=None)
        self.head_item = pg.ScatterPlotItem(size=11, brush=pg.mkBrush(*HEAD_C), pen=pg.mkPen('w'))
        self.tail_item = pg.ScatterPlotItem(size=11, brush=pg.mkBrush(*TAIL_C), pen=pg.mkPen('w'))
        self.click_item = pg.ScatterPlotItem(size=16, symbol='x', brush=pg.mkBrush(255, 230, 0),
                                             pen=pg.mkPen((255, 230, 0), width=2))
        self.lab_line = pg.PlotCurveItem(pen=pg.mkPen((255, 220, 0), width=2))
        self.lab_dots = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 220, 0), pen=pg.mkPen('k'))
        self.lab_head = pg.ScatterPlotItem(size=13, brush=pg.mkBrush(*HEAD_C), pen=pg.mkPen('w'))
        for it in (self.lab_line, self.lab_dots, self.lab_head):
            it.setZValue(20)
            self.vb.addItem(it)
        self.calib_line = pg.PlotCurveItem(pen=pg.mkPen((255, 255, 255), width=2), symbol='+', symbolSize=14,
                                           symbolPen=pg.mkPen((255, 255, 255), width=2))
        self.calib_line.setZValue(30)
        self.vb.addItem(self.calib_line)
        self.vhead_item = pg.ScatterPlotItem(size=16, symbol='+', pen=pg.mkPen(HEAD_C, width=3))
        self.vtail_item = pg.ScatterPlotItem(size=16, symbol='+', pen=pg.mkPen(TAIL_C, width=3))
        for it in (self.cont_item, self.trace_item, self.ntip_item, self.cl_item, self.head_item, self.tail_item, self.click_item,
                   self.vhead_item, self.vtail_item):
            self.vb.addItem(it)
        self.info_text = pg.TextItem('', color=(255, 255, 255), anchor=(0, 0))
        self.vb.addItem(self.info_text)
        self.search_text = pg.TextItem('', color=(255, 255, 255), anchor=(0, 1),
                                       fill=pg.mkBrush(230, 120, 0, 200))
        f = self.search_text.textItem.font(); f.setBold(True); f.setPointSizeF(11); self.search_text.setFont(f)
        self.search_text.setZValue(40)
        self.vb.addItem(self.search_text)
        self.vb.scene().sigMouseClicked.connect(self._on_view_click)
        vl.addWidget(self.glw, 1)

        bar = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton('▶')
        self.btn_play.setFixedWidth(36)
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._toggle_play)
        self.cmb_speed = QtWidgets.QComboBox()
        self.cmb_speed.addItems(['1×', '2×', '5×', '10×'])
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.set_frame)
        self.spin_frame = QtWidgets.QSpinBox()
        self.spin_frame.setKeyboardTracking(False)
        self.spin_frame.valueChanged.connect(self.set_frame)
        self.lbl_time = QtWidgets.QLabel('0.00 s')
        self.lbl_time.setMinimumWidth(80)
        self.chk_enh = QtWidgets.QCheckBox('High contrast')
        self.chk_enh.setToolTip('Shows the video in grey with locally enhanced contrast, so the body '
                                'edges, the segment rings and the boundary between touching parts '
                                'stand out.\nWorks during playback, validation and labelling '
                                '(switched on automatically for those two).')
        self.chk_enh.toggled.connect(lambda: self.set_frame(self.cur, force=True))
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
        for wdg in (self.btn_play, self.cmb_speed, self.chk_enh):
            bar.addWidget(wdg)
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.spin_frame)
        bar.addWidget(self.lbl_time)
        vl.addLayout(bar)
        left.addWidget(vw)

        # plots
        self.pw = pg.GraphicsLayoutWidget()
        self.plots = {}
        names = [
            ('length', 'Body length',
             'Length of the fitted centre line. Only meaningful where both tips are seen.'),
            ('angle', 'Angle of head and tail to the body axis (°)',
             'How far the head (red) and the tail (green) point away from the direction of the body.\n'
             '0 = in line with the body. Pale = tip not seen.'),
            ('speed', 'Speed',
             'Speed of the head tip (red), the tail tip (green) and the body centre (grey).'),
            ('activity', 'Activity: % of the body that is in a new place compared with one second earlier',
             'How much the animal moves, taken from its outline alone (not from the fitted line):\n'
             'the share of the body outline that was not body one second before.\n'
             '0 = lying still, 100 = moved away completely. Does not depend on the tips being found.'),
            ('moved', 'Distance moved so far',
             'Path of the centre of the body outline, added up from the start of the track.\n'
             'Movements smaller than 3 % of the body length are ignored, so a worm that only trembles\n'
             'in place stays flat. Taken from the outline, not from the fitted line.'),
            ('shape', 'Shape: straightness and compactness (0–1)',
             'Straightness (blue): head-to-tail distance / body length. 1 = stretched out, 0 = ends together.\n'
             'Compactness (orange): 0 = stretched out, higher = more balled up.'),
            ('coil', 'Coiling (turns): 0 = straight, 0.5 = a U, 1 = one full loop, 2 = a double coil',
             'All bends along the body added up, whatever their direction, in full turns.'),
            ('vis', 'Tip not seen (red = head, green = tail, grey = left out of the analysis)',
             'A tip counts as seen when it sticks out of the body outline or when the network finds it.\n'
             'Where it is not seen, its position is only where the fitted line stopped.'),
            ('search', 'Head exploration behavior (orange): body still, head moving. Drag the edges of a stretch to change it',
             'Stretches where the rear half of the body lies still while the head moves about,\n'
             'found automatically (group 5, "Find again…"). Drag the edges of an orange stretch to\n'
             'move them; add or remove stretches with the buttons in group 5 (or the H key).'),
            ('ident', 'Head/tail check: above 0 = the food pattern agrees with the labels. '
                      'Dots = frames you checked (green right, red wrong)',
             'Quality check for which end is the head.\nThe dark/light pattern of the gut along the body is '
             'compared in both directions: above 0 the labels agree with it, below 0 the reversed labelling '
             'fits better.\nOrange lines: the tracker exchanged head and tail there by itself.\n'
             'Green dots / red crosses: frames you checked by hand.'),
            ('quality', 'Fit coverage: share of the body outline that the fitted line explains '
                        '(below the red line = poor fit)',
             'Quality check for the fit. 1 = the fitted body covers the whole dark outline.\n'
             'A high value does not prove the route through a knot is right.'),
        ]
        self.plot_titles = {}
        for r, (key, lab, tip) in enumerate(names):
            p = self.pw.addPlot(row=r, col=0)
            ti = pg.TextItem(lab, color=(40, 40, 40), anchor=(0, 0), fill=pg.mkBrush(255, 255, 255, 215))
            f = ti.textItem.font(); f.setPointSizeF(8.0); ti.setFont(f)
            ti.setParentItem(p.getViewBox())
            ti.setPos(3, 0)
            ti.setZValue(50)
            self.plot_titles[key] = ti
            p.setToolTip(tip)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setMouseEnabled(y=False)
            p.getAxis('left').enableAutoSIPrefix(False)
            p.getAxis('left').setWidth(48)
            if r:
                p.setXLink(self.plots['length'])
            if r < len(names) - 1:
                p.getAxis('bottom').setStyle(showValues=False)
            self.plots[key] = p
        pv = self.plots['vis']
        pv.setYRange(0, 2, padding=0.05)
        pv.getAxis('left').setTicks([[(0.5, 'tail'), (1.5, 'head')]])
        pv.setMaximumHeight(70)
        pv.showGrid(x=True, y=False)
        psr = self.plots['search']
        psr.setYRange(0, 1, padding=0)
        psr.getAxis('left').setTicks([[]])
        psr.setMaximumHeight(55)
        psr.showGrid(x=True, y=False)
        ps = self.plots['shape']
        ps.setYRange(0, 1, padding=0.03)
        ps.getAxis('left').setTicks([[(0, '0'), (0.5, '0.5'), (1, '1')]])
        pc = self.plots['coil']
        pc.setYRange(0, 2.5, padding=0)
        pc.getAxis('left').setTicks([[(0, '0'), (1, '1'), (2, '2')]])
        ps.addLegend(offset=(-5, 2), colCount=2, labelTextSize='8pt')
        pi = self.plots['ident']
        pi.setMaximumHeight(85)
        pi.setYRange(-1, 1.5, padding=0)
        pi.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen('r', style=QtCore.Qt.DashLine)))
        self.event_lines = []
        self.plots['quality'].setMaximumHeight(100)
        self.plots['quality'].setLabel('bottom', 'time (s)')
        self.plots['angle'].addLegend(offset=(-5, 2), colCount=2, labelTextSize='8pt')
        self.plots['speed'].addLegend(offset=(-5, 2), colCount=3, labelTextSize='8pt')
        self.curves = {
            'length': self.plots['length'].plot(pen=pg.mkPen('k', width=1)),
            'head_angle_all': self.plots['angle'].plot(pen=pg.mkPen(HEAD_C + (60,), width=1)),
            'tail_angle_all': self.plots['angle'].plot(pen=pg.mkPen(TAIL_C + (60,), width=1)),
            'head_angle': self.plots['angle'].plot(pen=pg.mkPen(HEAD_C, width=1.2), name='head',
                                                   connect='finite'),
            'tail_angle': self.plots['angle'].plot(pen=pg.mkPen(TAIL_C, width=1.2), name='tail',
                                                   connect='finite'),
            'head_speed': self.plots['speed'].plot(pen=pg.mkPen(HEAD_C, width=1), name='head',
                                                   connect='finite'),
            'tail_speed': self.plots['speed'].plot(pen=pg.mkPen(TAIL_C, width=1), name='tail',
                                                   connect='finite'),
            'centroid_speed': self.plots['speed'].plot(pen=pg.mkPen(CEN_C, width=1),
                                                       name='centroid', connect='finite'),
            'quality': self.plots['quality'].plot(pen=pg.mkPen('k', width=1)),
            'straight': ps.plot(pen=pg.mkPen((30, 110, 200), width=1.2), name='straightness',
                                connect='finite'),
            'compact': ps.plot(pen=pg.mkPen((230, 130, 20), width=1.2), name='compactness',
                               connect='finite'),
            'coil': self.plots['coil'].plot(pen=pg.mkPen((120, 80, 170), width=1.2), connect='finite'),
            'moved': self.plots['moved'].plot(pen=pg.mkPen((224, 82, 127), width=1.4), connect='finite'),
            'activity': self.plots['activity'].plot(pen=pg.mkPen((15, 26, 46), width=1.2), connect='finite'),
            'ident': pi.plot(pen=pg.mkPen((120, 60, 170), width=1.2), connect='finite'),
            'val_ok': pi.plot(pen=None, symbol='o', symbolSize=6, symbolPen=None,
                              symbolBrush=pg.mkBrush(30, 150, 60)),
            'val_bad': pi.plot(pen=None, symbol='x', symbolSize=9,
                               symbolPen=pg.mkPen((220, 40, 40), width=2), symbolBrush=None),
            'head_vis': pv.plot(pen=None, fillLevel=1.0, brush=pg.mkBrush(*HEAD_C, 150),
                                stepMode='center'),
            'tail_vis': pv.plot(pen=None, fillLevel=0.0, brush=pg.mkBrush(*TAIL_C, 150),
                                stepMode='center'),
            'excl': pv.plot(pen=None, fillLevel=0.0, brush=pg.mkBrush(0, 0, 0, 35),
                            stepMode='center'),
        }
        self.plots['quality'].addItem(pg.InfiniteLine(0.85, angle=0,
                                                      pen=pg.mkPen('r', style=QtCore.Qt.DashLine)))
        self.vlines = []
        for p in self.plots.values():
            ln = pg.InfiniteLine(0, movable=True, pen=pg.mkPen((0, 120, 255), width=1.5))
            ln.sigPositionChanged.connect(self._on_vline)
            p.addItem(ln)
            self.vlines.append(ln)
        self.region = pg.LinearRegionItem(brush=pg.mkBrush(0, 120, 255, 25))
        self.region.sigRegionChangeFinished.connect(self._on_region)
        self.plots['length'].addItem(self.region)
        left.addWidget(self.pw)
        left.setSizes([430, 570])

        # control panel
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(455)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        split.addWidget(scroll)
        split.setSizes([1080, 470])

        g = QtWidgets.QGroupBox('1. Video / project')
        gl = QtWidgets.QGridLayout(g)
        b_open = QtWidgets.QPushButton('Open video…')
        b_open.clicked.connect(self.open_video)
        b_load = QtWidgets.QPushButton('Open project…')
        b_load.clicked.connect(self.open_project)
        self.b_save = QtWidgets.QPushButton('Save project')
        self.b_save.clicked.connect(self.save_project)
        self.lbl_video = QtWidgets.QLabel('no video')
        self.lbl_video.setWordWrap(True)
        b_batch = QtWidgets.QPushButton('Batch: a folder of videos…')
        b_batch.setToolTip('Pick a folder of videos. They open one after the other: draw the body on each, and its '
                           'tracking runs in the background (one video per processor core) while the next one opens.\n'
                           'Afterwards open any of them from the list to check and correct it.')
        b_batch.clicked.connect(self.start_batch)
        gl.addWidget(b_open, 0, 0)
        gl.addWidget(b_load, 0, 1)
        gl.addWidget(b_batch, 1, 0, 1, 2)
        gl.addWidget(self.b_save, 2, 0, 1, 2)
        gl.addWidget(self.lbl_video, 3, 0, 1, 2)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox('2. Detection and calibration')
        gl = QtWidgets.QFormLayout(g)
        self.spin_thr = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.05, maximum=2.0,
                                                 singleStep=0.05, value=0.25)
        self.spin_thr.setToolTip('Absorbance threshold for the body mask (higher = stricter)')
        self.spin_thr.valueChanged.connect(self._on_thr)
        self.chk_mask = QtWidgets.QCheckBox('Show body outline')
        self.chk_mask.setChecked(True)
        self.chk_mask.toggled.connect(lambda: self.set_frame(self.cur, force=True))
        self.chk_trace = QtWidgets.QCheckBox('Show what the network sees')
        self.chk_trace.setToolTip('Yellow dots: the network\'s trace of the body in this frame. Rings: the tips it '
                                  'found (red = head, green = tail, grey = undecided).\n'
                                  'Where the blue line is wrong but the yellow trace is right, the tracker is at '
                                  'fault. Where the yellow trace is wrong too, the network needs more labelled '
                                  'frames like this one.\nNeeds a loaded network; shown while the video is paused.')
        self.chk_trace.toggled.connect(lambda: self.set_frame(self.cur, force=True))
        self.chk_circle = QtWidgets.QCheckBox('Show detected dish rim')
        self.chk_circle.toggled.connect(self._update_circle)
        self.spin_dish = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0, maximum=500, value=0,
                                                  suffix=' mm', specialValueText='not set')
        self.spin_dish.setToolTip('Diameter of the detected (dashed) rim in mm; '
                                  'sets the px/mm calibration')
        self.spin_dish.valueChanged.connect(self._on_dish)
        self.spin_pxmm = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0, maximum=1000, value=0,
                                                  specialValueText='uncalibrated (px)')
        self.spin_pxmm.valueChanged.connect(self._recompute)
        self.lbl_rim = QtWidgets.QLabel('–')
        gl.addRow('Threshold', self.spin_thr)
        gl.addRow(self.chk_mask)
        gl.addRow(self.chk_trace)
        gl.addRow(self.chk_circle)
        gl.addRow('Rim diameter (detected)', self.lbl_rim)
        gl.addRow('Rim diameter (real)', self.spin_dish)
        gl.addRow('px / mm', self.spin_pxmm)
        self.b_calib = QtWidgets.QPushButton('Measure a known distance in the image…')
        self.b_calib.setCheckable(True)
        self.b_calib.setToolTip('Click this, then click the two ends of something whose real size you know '
                                '(a ruler, the dish, a grid) and enter its length in mm.')
        self.b_calib.toggled.connect(self._calib_toggled)
        gl.addRow(self.b_calib)
        self.cmb_cal = QtWidgets.QComboBox()
        self.cmb_cal.setToolTip('Calibrations you saved on this computer, for recordings made with the same '
                                'camera setup.')
        self.cmb_cal.activated.connect(self._calib_pick)
        b_cal_save = QtWidgets.QPushButton('Save as…')
        b_cal_save.clicked.connect(self._calib_save)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.cmb_cal, 1)
        hb.addWidget(b_cal_save)
        gl.addRow('Saved calibrations', hb)
        self._calib_pts = []
        self._calib_load()
        pl.addWidget(g)

        g = QtWidgets.QGroupBox('3. Tracking')
        gl = QtWidgets.QGridLayout(g)
        self.b_head = QtWidgets.QPushButton('✎ Draw the body here (head → tail)')
        self.b_head.setToolTip('Starts the track on the frame shown: draw the worm from the HEAD to the TAIL '
                               '(drag, or click points), then press Enter.\n'
                               'The drawn line is the fit on this frame, and the body\'s width and length are '
                               'measured from it, so this works even when the worm is coiled.\n'
                               'The drawing is also kept as a label (training data). '
                               'Drawing on a few more frames makes the body size surer.')
        self.b_head.clicked.connect(self.start_drawing)
        self.b_draw_undo = QtWidgets.QPushButton('↶ Undo (Backspace)')
        self.b_draw_undo.clicked.connect(lambda: self._lab_undo())
        self.b_draw_done = QtWidgets.QPushButton('✓ Done (Enter)')
        self.b_draw_done.clicked.connect(lambda: self._lab_done())
        self.b_draw_cancel = QtWidgets.QPushButton('Cancel (S)')
        self.b_draw_cancel.clicked.connect(lambda: self._lab_skip())
        self.draw_row = QtWidgets.QWidget()
        dr = QtWidgets.QHBoxLayout(self.draw_row)
        dr.setContentsMargins(0, 0, 0, 0)
        for b in (self.b_draw_undo, self.b_draw_done, self.b_draw_cancel):
            b.setFocusPolicy(QtCore.Qt.NoFocus)     # Enter / Space must not press a focused button
            dr.addWidget(b)
        self.draw_row.setVisible(False)
        self._lab_start = False
        self._start_pending = None
        self.spin_stop = QtWidgets.QSpinBox()
        self.spin_stop.setPrefix('until frame ')
        self.b_track = QtWidgets.QPushButton('▶ Track from current frame')
        self.b_track.clicked.connect(self.start_tracking)
        self.b_track.setProperty('primary', True)
        self.b_split = QtWidgets.QPushButton('⇉ Re-track on all cores…')
        self.b_split.setToolTip(
            'Tracks the whole video again, with the network, in pieces that run side by side on several '
            'processor cores:\nseveral times faster than "Track from current frame". The same as Colab does.\n'
            'Needs a video that is already tracked to the end (a rough first track is enough), because each piece '
            'starts from the existing line.\nAt the end head and tail are set from your hand-checked frames. '
            'The project as it was is kept as …before_retrack.npz.')
        self.b_split.clicked.connect(self.track_split)
        self.split_proc = None
        self.b_stop = QtWidgets.QPushButton('■ Stop')
        self.b_stop.clicked.connect(self.stop_tracking)
        self.b_stop.setEnabled(False)
        self.prog = QtWidgets.QProgressBar()
        self.lbl_status = QtWidgets.QLabel('')
        self.lbl_status.setWordWrap(True)
        self.b_net = QtWidgets.QPushButton('Load network (wormnet.pt)…')
        self.b_net.setToolTip('Optional. A trained WormNet lets the tracker follow the head or '
                              'tail when it lies on or along the body.\nA wormnet.pt next to the '
                              'video or in the folder Wriggle in your home folder is loaded automatically;\n'
                              'if there is none, the network that comes with Wriggle is used.\n'
                              'Applies to frames tracked from now on.')
        self.b_net.clicked.connect(self.load_network)
        self.lbl_net = QtWidgets.QLabel('Network: none (outline only)')
        self.lbl_net.setWordWrap(True)
        self.b_colab = QtWidgets.QPushButton('Export for Google Colab…')
        self.b_colab.setToolTip('Tracking with a network is slow without a graphics card. This collects what '
                                'Google Colab needs into a folder "Wriggle_Colab":\nthe project, the video, the '
                                'network, the notebook and, if the video is tracked and you labelled frames, the training pack.\n'
                                'Draw the body on one frame first; the video does not have to be tracked.')
        self.b_colab.clicked.connect(self.export_colab)
        head_box = QtWidgets.QWidget()
        hb = QtWidgets.QVBoxLayout(head_box)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.addWidget(self.b_head)
        hb.addWidget(self.draw_row)
        gl.addWidget(head_box, 0, 0, 1, 2)
        self.b_stop_here = QtWidgets.QPushButton('⇥ Stop at this frame')
        self.b_stop_here.setToolTip('Scrub to the frame where tracking should stop and press this: '
                                    'it becomes the "until frame". Then go back to where tracking should start '
                                    '(or draw the body there) and press Track.')
        self.b_stop_here.clicked.connect(self._stop_here)
        self.b_stop_end = QtWidgets.QPushButton('to the end')
        self.b_stop_end.setToolTip('Track to the last frame of the video.')
        self.b_stop_end.clicked.connect(lambda: self.tr is not None and self.spin_stop.setValue(self.tr.nfr - 1))
        stop_row = QtWidgets.QHBoxLayout()
        stop_row.addWidget(self.spin_stop, 3)
        stop_row.addWidget(self.b_stop_here, 3)
        stop_row.addWidget(self.b_stop_end, 2)
        gl.addLayout(stop_row, 1, 0, 1, 2)
        gl.addWidget(self.b_split, 9, 0, 1, 2)
        gl.addWidget(self.b_track, 2, 0)
        gl.addWidget(self.b_stop, 2, 1)
        gl.addWidget(self.prog, 3, 0, 1, 2)
        gl.addWidget(self.lbl_status, 4, 0, 1, 2)
        gl.addWidget(self.b_net, 5, 0, 1, 2)
        gl.addWidget(self.lbl_net, 6, 0, 1, 2)
        self.chk_nonet = QtWidgets.QCheckBox('Rough first track (fast, without the network)')
        self.chk_nonet.setToolTip('For a new video that will be tracked properly on Google Colab: Colab only needs '
                                  'a rough track to start from. The network and the slow search for a lost end are left out, '
                                  'which makes tracking several times faster.\n'
                                  'The network stays loaded and is used again as soon as you untick this.')
        self.chk_nonet.toggled.connect(self._toggle_net)
        gl.addWidget(self.chk_nonet, 7, 0, 1, 2)
        gl.addWidget(self.b_colab, 8, 0, 1, 2)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox('4. Corrections')
        gl = QtWidgets.QVBoxLayout(g)
        self.b_swap = QtWidgets.QPushButton('⇄ Swap head/tail from this frame on')
        self.b_swap.setToolTip('Use when the head and tail labels switched at this frame.')
        self.b_swap.clicked.connect(self.swap_here)
        self.b_retrack = QtWidgets.QPushButton('↻ Re-track from this frame (draw the body)')
        self.b_retrack.setToolTip('Discards the fit from this frame on, re-initialises from the '
                                  'body outline here and tracks again.')
        self.b_retrack.clicked.connect(self.retrack_here)
        self.b_clear = QtWidgets.QPushButton('✕ Delete fit from this frame on')
        self.b_clear.clicked.connect(self.clear_here)
        self.b_fixid = QtWidgets.QPushButton('✓ Fix head/tail from my clicks and labels')
        self.b_fixid.setToolTip('Uses every frame you checked by hand (validation clicks and drawn '
                                'labels) to put head and tail the right way round in between.\n'
                                'Where a right frame is followed by a wrong one, the labels are '
                                'exchanged from the point where the two ends swap places.\n'
                                'Afterwards the validation score no longer counts as an independent '
                                'test: run a fresh validation round for that.')
        self.b_fixid.clicked.connect(self.fix_identity)
        self.b_smooth = QtWidgets.QPushButton('≈ Steady the line over time')
        self.b_smooth.setToolTip('Removes the trembling of the line from frame to frame and jumps that last only a '
                                 'frame or two (each point takes the median of its positions over 7 frames).\n'
                                 'New tracks are steadied automatically; this button is for projects tracked '
                                 'with an earlier version. Slower, real movement is kept.')
        self.b_smooth.clicked.connect(self.smooth_track)
        for b in (self.b_swap, self.b_fixid, self.b_smooth, self.b_retrack, self.b_clear):
            gl.addWidget(b)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox('5. Analysis and export')
        gl = QtWidgets.QGridLayout(g)
        self.spin_a0 = QtWidgets.QDoubleSpinBox(decimals=1, maximum=1e6, suffix=' s')
        self.spin_a1 = QtWidgets.QDoubleSpinBox(decimals=1, maximum=1e6, suffix=' s')
        for s in (self.spin_a0, self.spin_a1):
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._on_range_spin)
        self.cmb_excl = QtWidgets.QComboBox()
        self.cmb_excl.addItems(['Keep all frames', 'Exclude: head tip not seen',
                                'Exclude: tail tip not seen',
                                'Exclude: either tip not seen'])
        self.cmb_excl.setToolTip('A tip counts as seen when it sticks out of the silhouette with '
                                 'background ahead of it, or (with a network loaded) when the '
                                 'network finds a tip there.\nOtherwise its position is only '
                                 'where the model stopped.\n'
                                 'Excluded frames are '
                                 'left out of the summary table and the CSV export (grey in the '
                                 '"Hidden" strip).')
        self.cmb_excl.currentIndexChanged.connect(lambda: (self._update_plots(),
                                                           self._update_table()))
        self.b_ex = QtWidgets.QPushButton('Leave out from this frame…')
        self.b_ex.setToolTip('Leave a stretch of the video out of the analysis by hand, for example a knot or a '
                             'moment when the dish was touched.\nGo to its first frame and press this (or X), then go '
                             'to its last frame and press it again. Esc cancels.\nThe stretch is shown in grey on '
                             'the plots and is left out of the table, the Results and Compare tabs and the CSV, '
                             'like frames with a tip not seen. The track itself is not changed.')
        self.b_ex.clicked.connect(self.mark_exclusion)
        self.b_exdel = QtWidgets.QPushButton('Put back the stretch here')
        self.b_exdel.setToolTip('Removes the hand-made exclusion that contains the current frame.')
        self.b_exdel.clicked.connect(self.remove_exclusion)
        self.lbl_ex = QtWidgets.QLabel('Left out by hand: nothing')
        self.lbl_ex.setWordWrap(True)
        self.b_srch = QtWidgets.QPushButton('Head exploration from this frame…')
        self.b_srch.setToolTip('Mark a stretch of head exploration by hand: go to its first frame and press this '
                               '(or H), then go to its last frame and press it again. Esc cancels.\n'
                               'The edges of every stretch can also be dragged on the orange strip of the plots.')
        self.b_srch.clicked.connect(self.mark_search)
        self.b_srchdel = QtWidgets.QPushButton('Remove the stretch here')
        self.b_srchdel.setToolTip('Removes the head-exploration stretch that contains the current frame.')
        self.b_srchdel.clicked.connect(self.remove_search)
        self.b_srchauto = QtWidgets.QPushButton('Find again…')
        self.b_srchauto.setToolTip('Finds the head-exploration stretches automatically again, with settings you can '
                                   'change.\nStretches you changed by hand are replaced.')
        self.b_srchauto.clicked.connect(self.detect_search_dialog)
        self.lbl_srch = QtWidgets.QLabel('Head exploration behavior: –')
        self.lbl_srch.setWordWrap(True)
        self.chk_rel = QtWidgets.QCheckBox('Speed relative to body (removes whole-body motion)')
        self.chk_rel.toggled.connect(self._update_plots)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Measure', 'Value', 'Unit'])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(330)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        b_csv = QtWidgets.QPushButton('Export per-frame CSV…')
        b_csv.clicked.connect(self.export_csv)
        b_sum = QtWidgets.QPushButton('Export summary CSV…')
        b_sum.clicked.connect(self.export_summary)
        b_vid = QtWidgets.QPushButton('Export overlay video…')
        b_vid.clicked.connect(self.export_video)
        gl.addWidget(QtWidgets.QLabel('Range'), 0, 0)
        gl.addWidget(self.spin_a0, 0, 1)
        gl.addWidget(self.spin_a1, 0, 2)
        gl.addWidget(self.cmb_excl, 1, 0, 1, 3)
        exrow = QtWidgets.QHBoxLayout()
        exrow.addWidget(self.b_ex)
        exrow.addWidget(self.b_exdel)
        gl.addLayout(exrow, 2, 0, 1, 3)
        gl.addWidget(self.lbl_ex, 3, 0, 1, 3)
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.b_srch)
        srow.addWidget(self.b_srchdel)
        srow.addWidget(self.b_srchauto)
        gl.addLayout(srow, 4, 0, 1, 3)
        gl.addWidget(self.lbl_srch, 5, 0, 1, 3)
        gl.addWidget(self.chk_rel, 6, 0, 1, 3)
        gl.addWidget(self.table, 7, 0, 1, 3)
        gl.addWidget(b_csv, 8, 0, 1, 3)
        gl.addWidget(b_sum, 9, 0, 1, 3)
        gl.addWidget(b_vid, 10, 0, 1, 3)
        pl.addWidget(g)
        g_an = g

        g = QtWidgets.QGroupBox('6. Validation (manual check)')
        gl = QtWidgets.QGridLayout(g)
        self.spin_nval = QtWidgets.QSpinBox(minimum=5, maximum=500, value=40)
        self.spin_nval.setSuffix(' random frames')
        self.b_val = QtWidgets.QPushButton('Start validation')
        self.b_val.setToolTip('Shows random frames from the analysis range WITHOUT the fitted '
                              'line. Click the head, then the tail. If you cannot tell which end is which, scrub a few frames '
                              'away and click there: the clicks count for the frame shown.\nThe app then reports how far '
                              'the track is from your clicks and how often head/tail are right.')
        self.b_val.clicked.connect(self.toggle_validation)
        self.b_val_skip = QtWidgets.QPushButton('This end is not visible')
        self.b_val_skip.clicked.connect(lambda: self._val_click(None))
        self.b_val_skip.setEnabled(False)
        self.b_val_next = QtWidgets.QPushButton('Go to next disagreement')
        self.b_val_next.clicked.connect(self.val_next_bad)
        self.b_val_clear = QtWidgets.QPushButton('Delete all clicks')
        self.b_val_clear.clicked.connect(self.val_clear)
        self.lbl_val = QtWidgets.QLabel('No validation clicks yet.')
        self.lbl_val.setWordWrap(True)
        gl.addWidget(self.spin_nval, 0, 0)
        gl.addWidget(self.b_val, 0, 1)
        self.b_val_undo = QtWidgets.QPushButton('Undo last click')
        self.b_val_undo.setToolTip('Takes back the last click of this validation round (also Backspace): '
                                   'first the tail, then the head, then the frame before.')
        self.b_val_undo.clicked.connect(self.val_undo)
        self.b_val_undo.setEnabled(False)
        self.b_val_del = QtWidgets.QPushButton('Delete the clicks on this frame')
        self.b_val_del.setToolTip('Removes your head and tail click from the frame shown, e.g. a misplaced one. '
                                  '"Go to next disagreement" takes you to the frames worth a second look.')
        self.b_val_del.clicked.connect(self.val_delete_here)
        gl.addWidget(self.b_val_skip, 1, 0)
        gl.addWidget(self.b_val_undo, 1, 1)
        gl.addWidget(self.lbl_val, 2, 0, 1, 2)
        gl.addWidget(self.b_val_next, 3, 0)
        gl.addWidget(self.b_val_clear, 3, 1)
        gl.addWidget(self.b_val_del, 4, 0, 1, 2)
        pl.addWidget(g)
        g_val = g

        g = QtWidgets.QGroupBox('7. Labelling (training data for the network)')
        gl = QtWidgets.QGridLayout(g)
        self.spin_nlab = QtWidgets.QSpinBox(minimum=5, maximum=500, value=40)
        self.spin_nlab.setSuffix(' frames')
        self.b_lab = QtWidgets.QPushButton('Start labelling')
        self.b_lab.setToolTip('Shows difficult frames (a tip not seen), the whole dish, without the fitted '
                              'line.\nDraw the body from the HEAD to the TAIL: press on the head, drag '
                              'along the body, release on the tail.\nYou can also click single points, '
                              'and mix strokes and clicks.\n'
                              'Right-click or Backspace = undo, Enter = done, S = skip.\n'
                              'Hold Space and drag to move the view; the mouse wheel zooms.\n'
                              'Every fourth labelled frame is kept aside to test new networks.')
        self.b_lab.clicked.connect(self.toggle_labelling)
        self.chk_snap = QtWidgets.QCheckBox('Snap strokes to the body centre')
        self.chk_snap.setChecked(True)
        self.chk_snap.setToolTip('When you drag along the body, the stroke is pulled to the middle '
                                 'between the two edges where the body is a single strand.\n'
                                 'Where the body touches or overlaps itself, and at the tips, the '
                                 'stroke is kept as you drew it.')
        self.b_lab_undo = QtWidgets.QPushButton('Undo stroke / click')
        self.b_lab_undo.clicked.connect(self._lab_undo)
        self.b_lab_done = QtWidgets.QPushButton('Done, next (Enter)')
        self.b_lab_done.clicked.connect(self._lab_done)
        self.b_lab_skip = QtWidgets.QPushButton("Can't tell, skip (S)")
        self.b_lab_skip.clicked.connect(self._lab_skip)
        self.b_lab_del = QtWidgets.QPushButton('Delete label on this frame')
        self.b_lab_del.setToolTip('Removes the body drawn on the frame shown (yellow line), e.g. one drawn wrong.')
        self.b_lab_del.clicked.connect(self._lab_delete)
        self.b_lab_prev = QtWidgets.QPushButton('◀ Previous label')
        self.b_lab_prev.setToolTip('Goes to the previous frame with a drawn body, to check it.')
        self.b_lab_prev.clicked.connect(lambda: self._lab_goto(-1))
        self.b_lab_next = QtWidgets.QPushButton('Next label ▶')
        self.b_lab_next.setToolTip('Goes to the next frame with a drawn body, to check it. The drawn body is the '
                                   'yellow line, its head the larger dot.')
        self.b_lab_next.clicked.connect(lambda: self._lab_goto(+1))
        self.b_lab_clear = QtWidgets.QPushButton('Delete all labels…')
        self.b_lab_clear.setToolTip('Removes every body drawn by hand in this video (asks first).\n'
                                    'Export for Google Colab again afterwards, so the old training pack is replaced.')
        self.b_lab_clear.clicked.connect(self._lab_clear)
        self.lbl_lab = QtWidgets.QLabel('No labelled frames yet.')
        self.lbl_lab.setWordWrap(True)
        gl.addWidget(self.spin_nlab, 0, 0)
        gl.addWidget(self.b_lab, 0, 1)
        gl.addWidget(self.b_lab_undo, 1, 1)
        gl.addWidget(self.b_lab_done, 2, 0)
        gl.addWidget(self.b_lab_skip, 2, 1)
        gl.addWidget(self.chk_snap, 3, 0, 1, 2)
        gl.addWidget(self.lbl_lab, 4, 0, 1, 2)
        gl.addWidget(self.b_lab_prev, 5, 0)
        gl.addWidget(self.b_lab_next, 5, 1)
        gl.addWidget(self.b_lab_del, 6, 0)
        gl.addWidget(self.b_lab_clear, 6, 1)
        self.b_lab_imp = QtWidgets.QPushButton('Import labels from another project…')
        self.b_lab_imp.setToolTip('Adds the hand-drawn bodies (and validation clicks) stored in another '
                                  'project of the same video, e.g. a copy you labelled while this one '
                                  'was being tracked.')
        self.b_lab_imp.clicked.connect(self.import_labels)
        gl.addWidget(self.b_lab_imp, 7, 0, 1, 2)
        self.b_train = QtWidgets.QPushButton('Train the network on this computer…')
        self.b_train.setToolTip(
            'Trains the network further on your drawn bodies, here instead of on Google Colab.\n'
            'Sensible with an NVIDIA graphics card (and a PyTorch that uses it: install from source) '
            'or on a Mac with Apple silicon;\nwithout either it takes many hours.\n'
            'Uses the drawn bodies of this video and of every video trained here before '
            f'(packs are kept in {TRAIN_DIR}).\nThe result is saved as {TRAINED_NET} '
            'and loaded; only a network that beats the starting one on the frames kept aside replaces it.')
        self.b_train.clicked.connect(self.train_local)
        gl.addWidget(self.b_train, 8, 0, 1, 2)
        self.b_train_folder = QtWidgets.QPushButton('Add labels from a folder of projects…')
        self.b_train_folder.setToolTip(
            'Pick a folder (e.g. the one with all your finished videos, sub-folders included).\n'
            'Every project with at least 8 drawn bodies, tracked to the end, gets its training pack built,\n'
            'so that "Train the network on this computer" uses all of them and does not forget older videos.\n'
            'The video must be where the project says, or next to the project. Packs already made are kept.')
        self.b_train_folder.clicked.connect(self.packs_from_folder)
        gl.addWidget(self.b_train_folder, 9, 0, 1, 2)
        self.folder_worker = None
        self.train_proc = None
        for b in (self.b_lab_undo, self.b_lab_done, self.b_lab_skip):
            b.setEnabled(False)
        pl.addWidget(g)
        pl.addStretch(1)
        self.ctrl_groups = [self.b_save, self.spin_thr, self.b_head, self.b_track, self.b_net, self.b_swap,
                            self.b_retrack, self.b_clear, g_an, g_val, g]
        self.statusBar().showMessage('Open a video to start.')

    def _set_enabled(self, on):
        for w in self.ctrl_groups:
            w.setEnabled(on)

    # ---- opening -----------------------------------------------------------------------
    def open_video(self, _=None, fn=None, tracker=None, ask=True):
        """Open a video. tracker: one with its background already built (batch: made while the
        previous video was being drawn on). ask=False: an existing project is opened without asking."""
        if fn is None:
            fn, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, 'Open video', '', 'Video (*.avi *.mp4 *.mov *.mkv);;All files (*)')
        if not fn:
            return
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        if self.tr is not None and self.project_fn and np.isfinite(self.tr.CL[:, 0, 0]).any():
            self.save_project(quiet=True)
        proj = os.path.splitext(fn)[0] + '_wormtrack.npz'
        if not ask and os.path.exists(proj):
            self._load_project_file(proj, fn)
            return
        try:
            self.tr = tracker if tracker is not None else Tracker(fn, thr=self.spin_thr.value())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, APP_NAME, str(e))
            return
        self.project_fn = proj
        self.lab_frames, self.lab_pts = [], []
        self.excl_ranges, self.excl_start = [], None
        self._update_excl_ui()
        self.search_bouts, self.search_edited, self.search_start = [], False, None
        self.search_params = dict(MX.SEARCH_DEFAULTS)
        self.val_frames = np.zeros(0, int)
        self.val_head = np.zeros((0, 2))
        self.val_tail = np.zeros((0, 2))
        if os.path.exists(self.project_fn):
            r = QtWidgets.QMessageBox.question(
                self, APP_NAME, 'A Wriggle project exists for this video. Open it?')
            if r == QtWidgets.QMessageBox.Yes:
                self._load_project_file(self.project_fn, fn)
                return
        self._after_open()
        self.statusBar().showMessage(f'Opened {os.path.basename(fn)}', 5000)
        if self.tr.bg is not None:                    # built beforehand (batch)
            self._bg_done('')
            return
        self.lbl_status.setText('Building background…')
        self._set_enabled(False)
        self.bgw = BgWorker(self.tr)
        self.bgw.progress.connect(lambda k, n: (self.prog.setMaximum(n), self.prog.setValue(k)))
        self.bgw.done.connect(self._bg_done)
        self.bgw.start()

    def start_batch(self, _=None, folder=None):
        from .batch import BatchWindow
        if self.batch is not None:
            self.batch.show()
            self.batch.raise_()
            return
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Folder with the videos (sub-folders too)')
        if not folder:
            return
        self.batch = BatchWindow(self, folder)
        self.batch.show()
        self.batch.start()

    def _bg_done(self, err):
        if err:
            QtWidgets.QMessageBox.critical(self, APP_NAME, err)
            return
        self._set_enabled(True)
        self._update_circle()
        self._auto_network()
        self._fill_end_states()
        self.lbl_status.setText('Press "Draw the body here", draw the worm from the head to the tail, '
                                'press Enter, then Track.')
        self.set_frame(self.cur, force=True)

    def load_network(self, _=None, path=None, quiet=False):
        if self.tr is None:
            return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self, 'Load network (select one or several files)', '', 'WormNet weights (*.pt)')
            if not path:
                return
            path = path if len(path) > 1 else path[0]
        try:
            self.tr.load_network(path)
        except Exception as e:
            if not quiet:
                QtWidgets.QMessageBox.warning(
                    self, APP_NAME, f'Could not load the network:\n{e}\n\n'
                                    'When running from source, PyTorch must be installed (pip install torch).')
            self.lbl_net.setText('Network: none (outline only)')
            return
        self._nh_keep = None
        self._net_label()
        if self.chk_nonet.isChecked():
            self._toggle_net(True)

    def _net_label(self):
        nh = self.tr.nh if self.tr is not None else None
        kept = getattr(self, '_nh_keep', None)
        if nh is not None:
            names = ', '.join(os.path.basename(f) for f in ([nh.path] if isinstance(nh.path, str) else nh.path))
            self.lbl_net.setText(f'Network: {names} on {nh.dev}. Used for frames tracked from now on.')
        elif kept is not None:
            names = ', '.join(os.path.basename(f) for f in ([kept.path] if isinstance(kept.path, str) else kept.path))
            self.lbl_net.setText(f'Network: {names} is loaded but switched off (outline only).')
        else:
            self.lbl_net.setText('Network: none (outline only)')

    def _toggle_net(self, off):
        if self.tr is None:
            return
        if self.worker is not None and self.worker.isRunning():
            self.statusBar().showMessage('Takes effect when you start tracking the next time: stop tracking first.', 6000)
            self.chk_nonet.blockSignals(True); self.chk_nonet.setChecked(not off); self.chk_nonet.blockSignals(False)
            return
        self.tr.rough = bool(off)
        if off and self.tr.nh is not None:
            self._nh_keep, self.tr.nh = self.tr.nh, None
        elif not off and getattr(self, '_nh_keep', None) is not None:
            self.tr.nh, self._nh_keep = self._nh_keep, None
        self._net_label()
        self.set_frame(self.cur, force=True)

    def _auto_network(self):
        """Loads every wormnet*.pt next to the video; if there is none there, from the folder
        Wriggle in the home folder, then from the app folder, then the network that comes with
        the app (resources)."""
        self._nh_keep = None
        fns = default_networks(self.tr.path)
        if fns:
            self.load_network(path=fns if len(fns) > 1 else fns[0], quiet=True)
            return
        self.lbl_net.setText('Network: none (outline only)')

    def _fill_end_states(self):
        tr = self.tr
        if tr.R is None:
            return
        todo = np.isfinite(tr.CL[:, 0, 0]) & ~np.isfinite(tr.ES[:, 1])
        if not todo.any():
            return
        self.lbl_status.setText('Checking which frames show a free head/tail tip '
                                '(one-off for this project)…')
        self.b_track.setEnabled(False)
        self.b_retrack.setEnabled(False)
        self.esw = EndStateWorker(tr)
        self.esw.progress.connect(lambda k, n: (self.prog.setRange(0, n), self.prog.setValue(k)))
        self.esw.done.connect(self._es_done)
        self.esw.start()

    def _es_done(self, err):
        self.b_track.setEnabled(True)
        self.b_retrack.setEnabled(True)
        if err:
            QtWidgets.QMessageBox.critical(self, APP_NAME, err)
            return
        self.lbl_status.setText('Free-tip check finished.')
        self._recompute()
        if self.project_fn:
            self.save_project(quiet=True)

    def open_project(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open project', '',
                                                      'Wriggle project (*.npz)')
        if fn:
            self._load_project_file(fn)

    def _load_project_file(self, fn, video=None):
        try:
            D = np.load(fn, allow_pickle=True)
            vid = video or str(D['video'])
            near = os.path.join(os.path.dirname(os.path.abspath(fn)),
                                os.path.basename(vid.replace('\\', '/')))
            if not os.path.exists(vid) and os.path.exists(near):
                vid = near
            if not os.path.exists(vid):
                QtWidgets.QMessageBox.information(self, APP_NAME,
                                                  f'Video not found:\n{vid}\nPlease locate it.')
                vid, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Locate video')
                if not vid:
                    return
            self.tr, extra = Tracker.load(fn, vid)
        except Exception:
            QtWidgets.QMessageBox.critical(self, APP_NAME, traceback.format_exc())
            return
        self.project_fn = fn
        self.spin_thr.blockSignals(True)
        self.spin_thr.setValue(self.tr.thr)
        self.spin_thr.blockSignals(False)
        if 'px_per_mm' in extra:
            self.spin_pxmm.setValue(float(extra['px_per_mm']))
        self.lab_frames, self.lab_pts = [], []
        self.excl_ranges, self.excl_start = [], None
        if 'lab_frames' in extra:
            for f, p in zip(np.asarray(extra['lab_frames'], int), np.asarray(extra['lab_pts'], float)):
                self.lab_frames.append(int(f))
                self.lab_pts.append(p[np.isfinite(p[:, 0])])
        self._lab_status()
        if 'val_frames' in extra:
            self.val_frames = np.asarray(extra['val_frames'], int)
            self.val_head = np.asarray(extra['val_head'], float).reshape(-1, 2)
            self.val_tail = np.asarray(extra['val_tail'], float).reshape(-1, 2)
        else:
            self.val_frames = np.zeros(0, int)
            self.val_head = np.zeros((0, 2))
            self.val_tail = np.zeros((0, 2))
        if 'exclusion' in extra:
            self.cmb_excl.setCurrentIndex(int(extra['exclusion']))
        if 'excl_ranges' in extra:
            self.excl_ranges = [[int(a), int(b)] for a, b in np.asarray(extra['excl_ranges'], int).reshape(-1, 2)]
        self._update_excl_ui()
        self.search_bouts, self.search_edited, self.search_start = [], False, None
        self.search_params = dict(MX.SEARCH_DEFAULTS)
        if 'search_params' in extra:
            try:
                self.search_params.update(json.loads(str(extra['search_params'])))
            except Exception:
                pass
        if 'search_bouts' in extra:
            self.search_bouts = [[int(a), int(b)] for a, b in np.asarray(extra['search_bouts'], int).reshape(-1, 2)]
            self.search_edited = bool(extra.get('search_edited', False))
            self._search_loaded = True
        else:
            self._search_loaded = False
        if 'rings' in extra:
            self.res_tab.set_rings(int(extra['rings']), bool(extra.get('rings_equal', False)))
        lp = dict(MX.LOCO_DEFAULTS)
        if 'loco_params' in extra:
            try:
                lp.update(json.loads(str(extra['loco_params'])))
            except Exception:
                pass
        self.res_tab.set_loco(lp)
        if 'dish_mm' in extra:
            self.spin_dish.blockSignals(True)
            self.spin_dish.setValue(float(extra['dish_mm']))
            self.spin_dish.blockSignals(False)
        self._after_open()
        self.statusBar().showMessage(f'Opened project {os.path.basename(fn)}', 5000)
        if self.tr.bg is None:
            self.bgw = BgWorker(self.tr)
            self.bgw.done.connect(self._bg_done)
            self.bgw.start()
        else:
            self._bg_done('')
        tracked = np.flatnonzero(np.isfinite(self.tr.CL[:, 0, 0]))
        if 'range' in extra and float(extra['range'][1]) > float(extra['range'][0]):
            self.region.setRegion((float(extra['range'][0]), float(extra['range'][1])))
        elif len(tracked):
            self.region.setRegion((tracked[0] / self.tr.fps, tracked[-1] / self.tr.fps))
        self._recompute()
        self._ensure_activity()

    def _after_open(self):
        tr = self.tr
        self.viewcap = cv2.VideoCapture(tr.path)
        self._viewpos = -1
        self.cache = {}
        self.setWindowTitle(f'{APP_NAME} — {os.path.basename(tr.path)}')
        self.lbl_video.setText(f'{os.path.basename(tr.path)}\n{tr.W}×{tr.H}, {tr.nfr} frames, '
                               f'{tr.fps:.2f} fps, {tr.nfr / tr.fps / 60:.1f} min')
        for w in (self.slider, self.spin_frame, self.spin_stop):
            w.blockSignals(True)
            w.setRange(0, tr.nfr - 1)
            w.blockSignals(False)
        self.spin_stop.setValue(tr.nfr - 1)
        dur = (tr.nfr - 1) / tr.fps
        for s in (self.spin_a0, self.spin_a1):
            s.setMaximum(dur)
        self.region.setBounds((0, dur))
        self.region.setRegion((0, dur))
        self.plots['length'].setXRange(0, dur, padding=0.01)
        self.head_click = None
        self.click_item.setData([], [])
        self.vb.autoRange()
        self.set_frame(0, force=True)
        self.vb.autoRange()
        self._recompute()

    # ---- frame display -----------------------------------------------------------------
    def _read_view(self, i):
        if i in self.cache:
            return self.cache[i]
        gap = i - (self._viewpos + 1)
        if 0 < gap <= 90 and self._viewpos >= 0:
            for _ in range(gap):                 # skipping forward is much cheaper than seeking
                self.viewcap.grab()
        elif gap != 0:
            self.viewcap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.viewcap.read()
        if not ok:
            self._viewpos = -1
            return None
        self._viewpos = i
        s = cv2.resize(f, self.tr.size, interpolation=cv2.INTER_AREA)
        if len(self.cache) > 300:
            self.cache.pop(next(iter(self.cache)))
        self.cache[i] = s
        return s

    def set_frame(self, i, force=False):
        if self.tr is None:
            return
        i = int(np.clip(i, 0, self.tr.nfr - 1))
        if i == self.cur and not force:
            return
        self.cur = i
        for w in (self.slider, self.spin_frame):
            w.blockSignals(True)
            w.setValue(i)
            w.blockSignals(False)
        t = i / self.tr.fps
        self.lbl_time.setText(f'{t:.2f} s')
        playing = self.btn_play.isChecked()
        if not playing or self._vline_clock.elapsed() > 250:   # moving the line redraws 7 plots
            if playing:
                self._vline_clock.restart()
            for ln in self.vlines:
                ln.blockSignals(True)
                ln.setValue(t)
                ln.blockSignals(False)
        if self.worker is not None and self.worker.isRunning():
            return  # live view is driven by the tracker
        if self.labelling or self.validating:
            self._draw_label_view(i)
            if self.validating:
                self._draw_val_clicks(i)
            return
        s = self._read_view(i)
        if s is None:
            return
        m = None
        if self.chk_mask.isChecked() and self.tr.bg is not None and not playing:
            m = self.tr.mask(s[..., 1], self._near(i))
        X = self.tr.CL[i]
        if self.validating:
            m, X = None, np.full_like(X, np.nan)
        self._draw(s, m, X / SCALE if np.isfinite(X).all() else None, i)
        self._draw_trace(i, playing)
        self._draw_val_clicks(i)
        self._draw_label(i)

    def _draw_trace(self, i, playing=False):
        """The network's own picture of this frame (see the tooltip of the checkbox)."""
        show = (self.chk_trace.isChecked() and not playing and self.tr is not None
                and getattr(self.tr, 'nh', None) is not None and self.tr.bg is not None)
        if show:
            try:
                _, g = self.tr.read(i)
                m = self.tr.mask(g, self._near(i))
                net = self.tr._net(m) if m.any() else None
            except Exception:
                net = None
            show = net is not None
        if not show:
            self.trace_item.setData([], [])
            self.ntip_item.setData([], [])
            if self.chk_trace.isChecked() and not playing and self.tr is not None \
                    and getattr(self.tr, 'nh', None) is None:
                self.statusBar().showMessage('No network loaded: nothing to show.', 4000)
            return
        P = net['pts']
        self.trace_item.setData(P[:, 0], P[:, 1])
        t = net['tips']
        from .wormmodel import tip_kinds
        col = {1: HEAD_C, -1: TAIL_C, 0: (150, 150, 150)}
        self.ntip_item.setData([dict(pos=(x, y), pen=pg.mkPen(*col[int(k)][:3], width=2))
                                for (x, y), k in zip(t[:, :2], tip_kinds(t))])

    def _draw(self, small, mask, X, i):
        if self.chk_enh.isChecked():
            rgb = cv2.cvtColor(self._clahe.apply(np.ascontiguousarray(small[..., 1])), cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self.img.setImage(rgb, autoLevels=False, levels=(0, 255))
        self.img.setRect(QtCore.QRectF(0, 0, small.shape[1], small.shape[0]))
        if mask is not None and mask.any():
            cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                                      cv2.CHAIN_APPROX_SIMPLE)
            pts = []
            for c in cnt:
                c = c[:, 0, :].astype(float)
                pts.append(np.vstack([c, c[:1], [np.nan, np.nan]]))
            P = np.vstack(pts)
            self.cont_item.setData(P[:, 0], P[:, 1])
        else:
            self.cont_item.setData([], [])
        if X is not None:
            self.cl_item.setData(X[:, 0], X[:, 1])
            self.head_item.setData([X[0, 0]], [X[0, 1]])
            self.tail_item.setData([X[-1, 0]], [X[-1, 1]])
        else:
            for it in (self.cl_item, self.head_item, self.tail_item):
                it.setData([], [])
        txt = f'frame {i}   {i / self.tr.fps:.2f} s'
        q = self.tr.Q[i]
        if np.isfinite(q[0]) and not self.validating:
            txt += f'   coverage {q[0]:.2f}'
        if self.validating:
            txt = f'frame {i}   validation {self._val_progress()}'
        elif self.M is not None and self.M['valid'][i]:
            if self.M['head_hidden'][i]:
                txt += '   head tip not seen'
            if self.M['tail_hidden'][i]:
                txt += '   tail tip not seen'
        self.info_text.setText(txt)
        self.info_text.setPos(4, 4)
        insrch = (not self.validating and not self.labelling and
                  any(a <= i <= b for a, b in self.search_bouts))
        self.search_text.setText(' head exploration ' if insrch else '')
        self.search_text.setVisible(insrch)
        self.search_text.setPos(4, small.shape[0] - 4)

    def _update_circle(self):
        c = self.tr.circle if self.tr is not None else None
        if c is None:
            self.circle_item.setVisible(False)
            return
        cx, cy, r = [float(v) for v in c]
        self.circle_item.setRect(cx - r, cy - r, 2 * r, 2 * r)
        self.circle_item.setVisible(self.chk_circle.isChecked())
        self.lbl_rim.setText(f'{2 * r * SCALE:.0f} px')

    def _on_dish(self, mm):
        if self.tr is None or self.tr.circle is None or mm <= 0:
            return
        self.spin_pxmm.setValue(2 * float(self.tr.circle[2]) * SCALE / mm)

    # ---- calibration ---------------------------------------------------------------------
    CAL_FILE = os.path.join(os.path.expanduser('~'), '.wormtrack_calibrations.json')

    def _calib_toggled(self, on):
        self._calib_pts = []
        self.calib_line.setData([], [])
        if on:
            self.b_head.setChecked(False)
            self.lbl_status.setText('Calibration: click the two ends of a known distance in the image '
                                    '(zoom in with the wheel for precision).')

    def _calib_click(self, q):
        self._calib_pts.append(q)
        P = np.array(self._calib_pts, float)
        self.calib_line.setData(P[:, 0], P[:, 1])
        if len(P) < 2:
            return
        px = float(np.linalg.norm(P[1] - P[0])) * SCALE
        mm, ok = QtWidgets.QInputDialog.getDouble(self, APP_NAME, f'The line is {px:.0f} px long.\n'
                                                  'Its real length in mm:', 10.0, 0.01, 10000.0, 2)
        self.b_calib.setChecked(False)
        if ok and px > 5:
            self.spin_pxmm.setValue(px / mm)
            self.lbl_status.setText(f'Calibrated: {px / mm:.2f} px per mm ({px:.0f} px = {mm:g} mm).')

    def _calib_load(self):
        import json
        try:
            self._cals = json.load(open(self.CAL_FILE, encoding='utf-8'))
        except Exception:
            self._cals = {}
        self.cmb_cal.clear()
        self.cmb_cal.addItem('choose…')
        for k, v in self._cals.items():
            self.cmb_cal.addItem(f'{k}  ({v:.2f} px/mm)', v)

    def _calib_pick(self, i):
        v = self.cmb_cal.itemData(i)
        if v:
            self.spin_pxmm.setValue(float(v))

    def _calib_save(self, _=None, name=None):
        import json
        v = self.spin_pxmm.value()
        if v <= 0:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Set px/mm first (measure a distance, enter the '
                                                              'rim diameter, or type the value).')
            return
        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, APP_NAME, 'Name for this calibration '
                                                      '(for example the camera and lens):')
            if not ok or not name.strip():
                return
        self._cals[name.strip()] = float(v)
        json.dump(self._cals, open(self.CAL_FILE, 'w', encoding='utf-8'), indent=1)
        self._calib_load()

    def _on_thr(self, v):
        if self.tr is not None:
            self.tr.thr = v
            self.set_frame(self.cur, force=True)

    # ---- playback ----------------------------------------------------------------------
    def _toggle_play(self, on):
        self.btn_play.setText('❚❚' if on else '▶')
        if on and self.tr:
            self._play_clock = QtCore.QElapsedTimer()
            self._play_clock.start()
            self._play_from = self.cur
            self._vline_clock = QtCore.QElapsedTimer()
            self._vline_clock.start()
        if on:
            self.play_timer.start(int(1000 / min(self.tr.fps, 30)) if self.tr else 33)
        else:
            self.play_timer.stop()
            if self.tr is not None:
                self.set_frame(self.cur, force=True)      # redraw with outline, sync the plots

    def _play_step(self):
        step = [1, 2, 5, 10][self.cmb_speed.currentIndex()]
        if self.cur + step >= self.tr.nfr:
            self.btn_play.setChecked(False)
            return
        # keep to the clock: if drawing a frame takes longer than the timer interval,
        # skip frames instead of falling behind
        target = self._play_from + int(self._play_clock.elapsed() / 1000.0 * self.tr.fps * step)
        nxt = max(self.cur + 1, min(target, self.cur + 90))
        if nxt >= self.tr.nfr:
            self.btn_play.setChecked(False)
            return
        self.set_frame(nxt)

    def _on_vline(self, ln):
        if self.tr is not None:
            self.set_frame(int(round(ln.value() * self.tr.fps)))

    # ---- clicks ------------------------------------------------------------------------
    def _on_view_click(self, ev):
        if self.tr is None:
            return
        if self.labelling:
            return                      # handled by LabelMouse
        if self.validating:
            if self._lab_filter.space:
                return                      # Space held: the view is being moved, not clicked
            if ev.button() == QtCore.Qt.LeftButton:
                p = self.vb.mapSceneToView(ev.scenePos())
                self._val_click((p.x() * SCALE, p.y() * SCALE))
            return
        if self.b_calib.isChecked():
            if ev.button() == QtCore.Qt.LeftButton:
                p = self.vb.mapSceneToView(ev.scenePos())
                self._calib_click((p.x(), p.y()))
            return
        if not self.b_head.isChecked():
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        self.head_click = (p.x(), p.y())
        self.click_item.setData([p.x()], [p.y()])
        self.b_head.setChecked(False)
        X = self.tr.CL[self.cur]
        if np.isfinite(X).all():
            h = np.array(self.head_click) * SCALE
            if np.linalg.norm(X[-1] - h) < np.linalg.norm(X[0] - h):
                self.lbl_status.setText('The click is nearer the current TAIL. If the labels '
                                        'are swapped, use "Swap head/tail from this frame on".')
                return
        try:                              # fit the body here straight away, so the line can be
            self.tr.init_at(self.cur, np.array(self.head_click) * SCALE)      # checked before tracking
        except Exception as e:
            self.lbl_status.setText(f'Head set at frame {self.cur}, but the body could not be fitted here '
                                    f'({e}). Try a frame where the worm lies free.')
            return
        self._recompute()
        self.set_frame(self.cur, force=True)
        self.save_project(quiet=True)
        self.lbl_status.setText(f'Head set at frame {self.cur}: check that the line follows the body, '
                                'then press Track, or export for Colab.')

    # ---- validation --------------------------------------------------------------------
    def _val_progress(self):
        if not self.val_queue:
            return ''
        done = self._val_total - len(self.val_queue) + 1
        return f'{done}/{self._val_total}: click the {self._val_end.upper()}'

    def toggle_validation(self):
        if self.validating:
            self._val_finish()
            return
        ok = np.flatnonzero(self._sel() & self.M['valid'])
        ok = np.setdiff1d(ok, self.val_frames)
        if self.lab_frames:               # not on or next to a body drawn by hand: the line is
            near = (np.array(self.lab_frames, int)[:, None] + np.arange(-3, 4)[None]).ravel()
            ok = np.setdiff1d(ok, near)   # laid along the drawing there, so it would always agree
        n = min(self.spin_nval.value(), len(ok))
        if n == 0:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No tracked frames in the '
                                                              'analysis range.')
            return
        rng = np.random.default_rng()
        bins = np.array_split(ok, n)                    # spread evenly over the range
        pick = [int(rng.choice(b)) for b in bins if len(b)]
        rng.shuffle(pick)
        self.val_queue = pick
        self._val_total = len(pick)
        self._val_end = 'head'
        self._val_cur = [np.nan, np.nan], [np.nan, np.nan]
        self.validating = True
        self._enh_before = self.chk_enh.isChecked()
        self.chk_enh.blockSignals(True); self.chk_enh.setChecked(True); self.chk_enh.blockSignals(False)
        self.btn_play.setChecked(False)
        self.b_val.setText('Stop validation')
        self._val_hist = []
        self.b_val_skip.setEnabled(True)
        self.b_val_undo.setEnabled(True)
        self.lbl_val.setText('Fitted line is hidden and the whole dish is shown. Click the HEAD, then '
                             'the TAIL, in each frame. Use the button if an end is not visible. '
                             'The wheel zooms in; "High contrast" can be switched off below the video.')
        self.set_frame(self.val_queue[0], force=True)

    def _val_click(self, xy):
        """A validation click. It counts for the frame on screen: to see which end is which you may
        scrub a little away from the frame offered and click there instead. Head and tail must be
        clicked on the same frame."""
        if not self.validating or not self.val_queue:
            return
        f = int(self.cur)
        h, t = self._val_cur
        if self._val_end == 'tail' and getattr(self, '_val_head_frame', f) != f:
            # the head was clicked on another frame: start this frame afresh with its head
            h[:] = (np.nan, np.nan)
            self._val_end = 'head'
            self.statusBar().showMessage(f'Head and tail must be on the same frame: frame {f}, click the head.', 6000)
        if self._val_end == 'head':
            if xy is not None:
                h[:] = xy
            self._val_head_frame = f
            self._val_end = 'tail'
            self.info_text.setText(f'frame {self.cur}   validation {self._val_progress()}')
            self._draw_val_clicks(self.cur)
            return
        if xy is not None:
            t[:] = xy
        offered = self.val_queue.pop(0)
        self._val_hist.append((f, offered, bool(np.isfinite(h[0]) or np.isfinite(t[0]))))
        if np.isfinite(h[0]) or np.isfinite(t[0]):
            keep = self.val_frames != f                 # a frame checked twice: the newest clicks count
            self.val_frames = np.r_[self.val_frames[keep], f]
            self.val_head = np.vstack([self.val_head[keep], h])
            self.val_tail = np.vstack([self.val_tail[keep], t])
        self._val_end = 'head'
        self._val_cur = [np.nan, np.nan], [np.nan, np.nan]
        if self.val_queue:
            self.set_frame(self.val_queue[0], force=True)
        else:
            self._val_finish()

    def val_undo(self):
        """Take back the last validation click: the tail, then the head, then the frame before."""
        if not self.validating:
            return
        h, t = self._val_cur
        if self._val_end == 'tail':
            h[:] = (np.nan, np.nan)
            self._val_end = 'head'
        elif self._val_hist:
            f, offered, stored = self._val_hist.pop()
            if stored and len(self.val_frames) and self.val_frames[-1] == f:
                self.val_frames = self.val_frames[:-1]
                self.val_head, self.val_tail = self.val_head[:-1], self.val_tail[:-1]
            self.val_queue.insert(0, offered)
            self._val_cur = [np.nan, np.nan], [np.nan, np.nan]
            self.set_frame(f, force=True)
        self.info_text.setText(f'frame {self.cur}   validation {self._val_progress()}')
        self._draw_val_clicks(self.cur)

    def val_delete_here(self):
        if self.validating or self.tr is None:
            return
        keep = self.val_frames != self.cur
        if keep.all():
            self.statusBar().showMessage('No validation click on this frame.', 4000)
            return
        self.val_frames = self.val_frames[keep]
        self.val_head, self.val_tail = self.val_head[keep], self.val_tail[keep]
        self._update_validation()
        self._update_table()
        self.set_frame(self.cur, force=True)
        self.save_project(quiet=True) if self.project_fn else None

    def _val_finish(self):
        self._view_for = None
        self.validating = False
        self.val_queue = []
        self._val_hist = []
        self.b_val.setText('Start validation')
        self.b_val_skip.setEnabled(False)
        self.b_val_undo.setEnabled(False)
        self._update_validation()
        self._update_table()
        self.chk_enh.blockSignals(True); self.chk_enh.setChecked(self._enh_before); self.chk_enh.blockSignals(False)
        self.vb.autoRange()
        self.set_frame(self.cur, force=True)
        self.vb.autoRange()
        self.save_project(quiet=True) if self.project_fn else None

    def _draw_val_clicks(self, i):
        h = t = None
        if self.validating:
            h, t = self._val_cur
        else:
            j = np.flatnonzero(self.val_frames == i)
            if len(j):
                h, t = self.val_head[j[-1]], self.val_tail[j[-1]]
        for it, p in ((self.vhead_item, h), (self.vtail_item, t)):
            if p is not None and np.isfinite(p[0]):
                it.setData([p[0] / SCALE], [p[1] / SCALE])
            else:
                it.setData([], [])

    def _update_validation(self):
        self.val_res = None
        if self.tr is None or len(self.val_frames) == 0:
            self.curves['val_ok'].setData([], [])
            self.curves['val_bad'].setData([], [])
            if not self.validating:
                self.lbl_val.setText('No validation clicks yet.')
            return
        width = 2 * (self.tr.R or 9.0) * SCALE
        hid = (self.M['head_hidden'], self.M['tail_hidden']) if self.M is not None else None
        rows, res = MX.validate(self.tr.CL, self.val_frames, self.val_head, self.val_tail,
                                width, self._pxmm(), hid)
        self.val_rows, self.val_res = rows, res
        t = self.val_frames / self.tr.fps
        ok = res['ident'] == 1
        bad = res['ident'] == 0
        self.curves['val_ok'].setData(t[ok], np.full(ok.sum(), 1.25))
        self.curves['val_bad'].setData(t[bad], np.full(bad.sum(), 1.25))
        if not self.validating:
            self.lbl_val.setText('\n'.join(f"{a.replace('Validation: ', '')}: {b} {c}"
                                           for a, b, c in rows))

    def val_next_bad(self):
        if self.val_res is None:
            return
        fr = np.sort(self.val_frames[self.val_res['bad']])
        if len(fr) == 0:
            self.statusBar().showMessage('No disagreements among the validated frames.', 5000)
            return
        later = fr[fr > self.cur]
        self.set_frame(int(later[0] if len(later) else fr[0]))

    def val_clear(self):
        if len(self.val_frames) == 0:
            return
        r = QtWidgets.QMessageBox.question(self, APP_NAME, 'Delete all validation clicks?')
        if r == QtWidgets.QMessageBox.Yes:
            self.val_frames = np.zeros(0, int)
            self.val_head = np.zeros((0, 2))
            self.val_tail = np.zeros((0, 2))
            self._update_validation()
            self._update_table()
            self.set_frame(self.cur, force=True)

    # ---- labelling (training data) -----------------------------------------------------
    def _lab_centre(self, i):
        X = self.tr.CL[i]
        if np.isfinite(X).all():
            return X.astype(float).mean(0)
        return np.array([self.tr.W / 2, self.tr.H / 2])

    def _near(self, i):
        """Where the worm is in frame i, for picking the right dark object: the fitted line,
        or the head click while nothing is fitted yet."""
        X = self.tr.CL[i]
        if np.isfinite(X).all():
            return X.astype(float) / SCALE
        if getattr(self, 'head_click', None) is not None:
            return np.array(self.head_click, float)[None]
        return None

    def _draw_label_view(self, i):
        """Enlarged, half-resolution view around the worm, without any fitted line."""
        self.viewcap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.viewcap.read()
        self._viewpos = -1
        if not ok:
            return
        self._lab_dt = None
        if self.tr.bg is not None:
            from scipy.ndimage import distance_transform_edt
            gq = cv2.resize(f, self.tr.size, interpolation=cv2.INTER_AREA)[..., 1]
            self._lab_dt = distance_transform_edt(self.tr.mask(gq, self._near(i)))
        # The whole picture is shown, at full resolution, never a window around the worm: the
        # window was laid around the outline found near the fitted line, and when that outline
        # was only a piece of the worm (thin body on the wall ring), the rest was cut off and
        # could not be drawn or clicked. The wheel zooms in for precision.
        x0 = y0 = 0
        crop = f
        cw, ch = crop.shape[1], crop.shape[0]
        if self.chk_enh.isChecked():
            rgb = cv2.cvtColor(self._clahe.apply(crop[..., 1]), cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        self.img.setImage(rgb, autoLevels=False, levels=(0, 255))
        rect = QtCore.QRectF(x0 / SCALE, y0 / SCALE, cw / SCALE, ch / SCALE)
        self.img.setRect(rect)
        for it in (self.cont_item, self.cl_item, self.head_item, self.tail_item,
                   self.vhead_item, self.vtail_item, self.click_item):
            it.setData([], [])               # (the "Set head" cross too: it belongs to another
        self.vb.disableAutoRange()           #  frame, and made the view zoom out to include it)
        # The whole dish is shown when the next frame to check or draw comes up; scrubbing or
        # playing from there keeps the zoom you set.
        queue = self.val_queue if self.validating else self.lab_queue
        if queue and i == queue[0] and getattr(self, '_view_for', None) != (self.validating, i):
            self.vb.setRange(rect, padding=0.02)
            self._view_for = (self.validating, i)
        elif getattr(self, '_view_for', None) is None:
            self.vb.setRange(rect, padding=0.02)
            self._view_for = (self.validating, i)
        self._zoom_rect = rect
        if self.validating:
            self.info_text.setText(f'frame {i}   validation {self._val_progress()}')
            self.info_text.setPos(rect.left() + 2, rect.top() + 2)
            for it in (self.lab_line, self.lab_dots, self.lab_head):
                it.setData([], [])
            return
        left = len(self.lab_queue)
        self.info_text.setText(f'frame {i}   draw the body, HEAD first, then Enter' if self._lab_start else
                               f'frame {i}   labelling: {self._lab_total - left + 1}/{self._lab_total}'
                               '   draw the body, HEAD first')
        self.info_text.setPos(rect.left() + 2, rect.top() + 2)
        self._draw_label(i)

    def _draw_label(self, i):
        pts = None
        if self.labelling:
            pts = np.array(self.lab_cur, float).reshape(-1, 2)
            if self._stroke:
                pts = np.vstack([pts, np.array(self._stroke, float) * SCALE])
        elif i in self.lab_frames:
            pts = self.lab_pts[self.lab_frames.index(i)]
        if pts is None or len(pts) == 0:
            for it in (self.lab_line, self.lab_dots, self.lab_head):
                it.setData([], [])
            return
        q = pts / SCALE
        self.lab_line.setData(q[:, 0], q[:, 1])
        self.lab_dots.setData(q[1:, 0], q[1:, 1])
        self.lab_head.setData(q[:1, 0], q[:1, 1])

    def toggle_labelling(self):
        if self.labelling:
            self._lab_finish()
            return
        if self.M is None:
            return
        M = self.M
        cand = np.flatnonzero(self._sel() & M['valid'])
        taken = np.array(self.lab_frames + list(self.val_frames), int)
        if len(taken):
            cand = cand[np.abs(cand[:, None] - taken[None]).min(1) > 15]
        n = min(self.spin_nlab.value(), len(cand))
        if n == 0:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No tracked frames in the '
                                                              'analysis range.')
            return
        rng = np.random.default_rng()
        hard = cand[M['head_hidden'][cand] | M['tail_hidden'][cand]]
        easy = cand[~(M['head_hidden'][cand] | M['tail_hidden'][cand])]
        nh = min(len(hard), int(round(0.75 * n)))
        pick = []
        for pool, k in ((hard, nh), (easy, min(len(easy), n - nh))):
            if k > 0:
                pick += [int(rng.choice(b)) for b in np.array_split(pool, k) if len(b)]
        rng.shuffle(pick)
        self.lab_queue, self._lab_total, self.lab_cur = pick, len(pick), []
        self.labelling = True
        self._enh_before = self.chk_enh.isChecked()
        self.chk_enh.blockSignals(True); self.chk_enh.setChecked(True); self.chk_enh.blockSignals(False)
        self.lab_groups, self._stroke = [], None
        self.btn_play.setChecked(False)
        self.b_lab.setText('Stop labelling')
        for b in (self.b_lab_undo, self.b_lab_done, self.b_lab_skip):
            b.setEnabled(True)
        self.lbl_lab.setText('Draw the body from the HEAD to the TAIL (drag, or click points), then '
                             'Enter. Right-click undoes. S skips a frame you cannot read. '
                             'Hold Space and drag to move the view; the wheel zooms.')
        self.setFocus()
        self.set_frame(self.lab_queue[0], force=True)

    def start_drawing(self, _=None):
        """Draw the body on the frame shown, to start (or restart) the track there."""
        if self.tr is None or self.labelling or self.validating:
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.btn_play.setChecked(False)
        self._lab_start = True
        self._start_pending = None
        self._view_for = None
        self._draw_buttons(True)
        self.lab_queue, self._lab_total, self.lab_cur = [int(self.cur)], 1, []
        self.labelling = True
        self._enh_before = self.chk_enh.isChecked()
        self.chk_enh.blockSignals(True); self.chk_enh.setChecked(True); self.chk_enh.blockSignals(False)
        self.lab_groups, self._stroke = [], None
        for b in (self.b_lab_undo, self.b_lab_done, self.b_lab_skip):
            b.setEnabled(True)
        self.lbl_status.setText('Draw the body from the HEAD to the TAIL (drag, or click points), then press Enter. '
                                'Right-click or Backspace undoes, S cancels. The wheel zooms; hold Space and drag '
                                'to move the view.')
        self.setFocus()
        self.set_frame(self.cur, force=True)

    def _draw_buttons(self, on):
        """Undo / Done / Cancel right under "Draw the body here" while drawing a start."""
        self.draw_row.setVisible(on)
        self.b_head.setEnabled(not on)
        if on:
            self.b_head.setText('✎ Drawing: head first, then Enter')
        else:
            self.b_head.setText('✎ Draw the body here (head → tail)')

    def _init_from_drawing(self, f, pts):
        tr = self.tr
        tr.set_anchors(self.lab_frames, self.lab_pts)
        X = tr.CL[f]
        flip = bool(np.isfinite(X).all() and np.linalg.norm(X[0] - pts[-1]) + np.linalg.norm(X[-1] - pts[0])
                    < np.linalg.norm(X[0] - pts[0]) + np.linalg.norm(X[-1] - pts[-1]))
        try:
            note = tr.init_from_line(f, pts)
        except Exception as e:
            traceback.print_exc()
            self.lbl_status.setText(f'The body could not be used at frame {f} ({type(e).__name__}: {e}).')
            return False
        self.head_click = (float(pts[0][0]) / SCALE, float(pts[0][1]) / SCALE)
        self._prof_n = None
        self._recompute()
        self.set_frame(f, force=True)
        self.save_project(quiet=True)
        if self.batch is not None and self.batch.cur is not None:
            self.batch.fill()
            self.lbl_status.setText(f'Body drawn at frame {f}. Press "Track this one in the background, open the '
                                    'next" in the batch window (or draw again).')
            return True
        self.lbl_status.setText(
            f'Body drawn at frame {f}: tracking starts from it. Press "Track from current frame", or export for Colab.'
            + (' The labels after this frame were the other way round: re-track from here.' if flip else '')
            + (f'\n{note[0].upper() + note[1:]}.' if note else ''))
        return True

    def _lab_undo(self):
        if self.labelling and self.lab_cur:
            k = self.lab_groups.pop() if self.lab_groups else 1
            del self.lab_cur[-k:]
            self._draw_label(self.cur)

    def _lab_mouse(self, kind, pos):
        """Mouse on the video view in labelling mode (pos in viewport pixels)."""
        p = self.vb.mapSceneToView(self.glw.mapToScene(pos.toPoint()))
        q = (p.x(), p.y())
        if kind == 'press' or self._stroke is None:
            self._stroke = [q]
        elif np.hypot(q[0] - self._stroke[-1][0], q[1] - self._stroke[-1][1]) >= 1.0:
            self._stroke.append(q)
        if kind == 'release':
            S, self._stroke = np.array(self._stroke, float), None
            length = np.linalg.norm(np.diff(S, axis=0), axis=1).sum() if len(S) > 1 else 0.0
            if length < 4:                         # a click: one point where it was released
                self.lab_cur.append((q[0] * SCALE, q[1] * SCALE))
                self.lab_groups.append(1)
            else:
                self._lab_add_stroke(S)
        self._draw_label(self.cur)

    def _lab_add_stroke(self, S):
        if self.chk_snap.isChecked() and self._lab_dt is not None and self.tr.R:
            for _ in range(2):                    # second pass uses the straightened direction
                S = snap_stroke(S, self._lab_dt, self.tr.R)
                if len(S) >= 7:
                    k = np.ones(5) / 5
                    S[2:-2] = np.c_[np.convolve(S[:, 0], k, 'valid'), np.convolve(S[:, 1], k, 'valid')]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
        n = max(2, int(d[-1] / 8) + 1)            # one point about every 32 full-res px
        u = np.linspace(0, d[-1], n)
        P = np.c_[np.interp(u, d, S[:, 0]), np.interp(u, d, S[:, 1])]
        self.lab_cur += [(x * SCALE, y * SCALE) for x, y in P]
        self.lab_groups.append(n)

    def _lab_next(self):
        self.lab_cur, self.lab_groups, self._stroke = [], [], None
        if self.lab_queue:
            self.lab_queue.pop(0)
        if self.lab_queue:
            self.set_frame(self.lab_queue[0], force=True)
        else:
            self._lab_finish()

    def _lab_done(self):
        if not self.labelling:
            return
        if len(self.lab_cur) < 4:
            self.statusBar().showMessage('At least 4 clicks are needed (head first, tail last).', 4000)
            return
        f = self.cur
        if f in self.lab_frames:
            k = self.lab_frames.index(f)
            self.lab_frames.pop(k); self.lab_pts.pop(k)
        self.lab_frames.append(int(f))
        self.lab_pts.append(np.array(self.lab_cur, float))
        if self._lab_start:
            self._start_pending = (int(f), np.array(self.lab_cur, float))
        if self.project_fn and len(self.lab_frames) % 3 == 0:
            self.save_project(quiet=True)          # keep labels safe during a session
        self._lab_next()

    def _lab_skip(self):
        if self.labelling:
            self._lab_next()

    def _lab_finish(self):
        self._view_for = None
        self._draw_buttons(False)
        start, pending = self._lab_start, self._start_pending
        self._lab_start, self._start_pending = False, None
        self.labelling = False
        self.lab_queue, self.lab_cur, self.lab_groups, self._stroke = [], [], [], None
        self.b_lab.setText('Start labelling')
        for b in (self.b_lab_undo, self.b_lab_done, self.b_lab_skip):
            b.setEnabled(False)
        self._lab_status()
        self.chk_enh.blockSignals(True); self.chk_enh.setChecked(self._enh_before); self.chk_enh.blockSignals(False)
        self.vb.autoRange()
        self.set_frame(self.cur, force=True)
        self.vb.autoRange()
        if start:
            if pending is not None:
                self._init_from_drawing(*pending)
            else:
                self.lbl_status.setText('Drawing cancelled.')
            return
        if self.project_fn:
            self.save_project(quiet=True)

    def _lab_delete(self):
        if self.cur in self.lab_frames and not self.labelling:
            k = self.lab_frames.index(self.cur)
            self.lab_frames.pop(k); self.lab_pts.pop(k)
            self._lab_status()
            self.set_frame(self.cur, force=True)
            if self.project_fn:
                self.save_project(quiet=True)
            self.statusBar().showMessage(f'Label on frame {self.cur} deleted.', 5000)

    def _lab_goto(self, step):
        """Next / previous frame with a drawn body, for checking the labels one by one."""
        if self.tr is None or self.labelling or self.validating or not self.lab_frames:
            return
        fr = np.array(sorted(self.lab_frames), int)
        if step > 0:
            later = fr[fr > self.cur]
            f = later[0] if len(later) else fr[0]
        else:
            earlier = fr[fr < self.cur]
            f = earlier[-1] if len(earlier) else fr[-1]
        self.set_frame(int(f))
        k = int(np.flatnonzero(fr == f)[0]) + 1
        self.statusBar().showMessage(f'Label {k} of {len(fr)} (frame {int(f)}): yellow line, head = larger dot. '
                                     '"Delete label on this frame" removes it.', 8000)

    def _lab_clear(self):
        if self.tr is None or self.labelling or self.validating or not self.lab_frames:
            return
        n = len(self.lab_frames)
        r = QtWidgets.QMessageBox.question(
            self, APP_NAME, f'Delete all {n} bodies drawn by hand in this video?\n\n'
            'This cannot be undone (keep a copy of the project if unsure). '
            'Afterwards use "Export for Google Colab" again, so the old training pack in Drive is replaced.')
        if r != QtWidgets.QMessageBox.Yes:
            return
        self.lab_frames, self.lab_pts = [], []
        self._lab_status()
        self.set_frame(self.cur, force=True)
        if self.project_fn:
            self.save_project(quiet=True)
        self.statusBar().showMessage(f'{n} labels deleted.', 8000)

    def import_labels(self, _=None, fn=None):
        if self.tr is None or self.labelling or self.validating:
            return
        if fn is None:
            fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Import labels from project', '',
                                                          'Wriggle project (*.npz)')
            if not fn:
                return
        try:
            D = np.load(fn, allow_pickle=True)
            nl = nv = 0
            if 'lab_frames' in D.files:
                for f, p in zip(np.asarray(D['lab_frames'], int), np.asarray(D['lab_pts'], float)):
                    if int(f) not in self.lab_frames and 0 <= f < self.tr.nfr:
                        self.lab_frames.append(int(f))
                        self.lab_pts.append(p[np.isfinite(p[:, 0])])
                        nl += 1
            if 'val_frames' in D.files and len(D['val_frames']):
                vf = np.asarray(D['val_frames'], int)
                new = ~np.isin(vf, self.val_frames) & (vf < self.tr.nfr)
                if new.any():
                    self.val_frames = np.r_[self.val_frames, vf[new]]
                    self.val_head = np.vstack([self.val_head, np.asarray(D['val_head'], float).reshape(-1, 2)[new]])
                    self.val_tail = np.vstack([self.val_tail, np.asarray(D['val_tail'], float).reshape(-1, 2)[new]])
                    nv = int(new.sum())
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f'Could not read labels from that file:\n{e}')
            return
        self._lab_status()
        self._update_validation()
        self._update_table()
        self.set_frame(self.cur, force=True)
        if self.project_fn:
            self.save_project(quiet=True)
        self.statusBar().showMessage(f'Imported {nl} labelled frames and {nv} validation frames.', 8000)

    def _lab_status(self):
        n = len(self.lab_frames)
        if n == 0:
            self.lbl_lab.setText('No labelled frames yet.')
        else:
            hold = n // 4
            self.lbl_lab.setText(f'Labelled frames: {n} ({n - hold} for training, {hold} kept aside '
                                 f'for testing). Saved in the project.')

    def _lab_arrays(self):
        cap = max([len(p) for p in self.lab_pts] + [1])
        P = np.full((len(self.lab_pts), cap, 2), np.nan)
        for k, p in enumerate(self.lab_pts):
            P[k, :len(p)] = p
        return np.array(self.lab_frames, int), P

    # ---- tracking ----------------------------------------------------------------------
    def _stop_here(self, _=None):
        if self.tr is None:
            return
        self.spin_stop.setValue(int(self.cur))
        self.statusBar().showMessage(f'Tracking will stop at frame {self.cur}. Go to the frame to start from '
                                     '(or draw the body there) and press Track.', 8000)

    def start_tracking(self, _=None, force_init=False):
        tr = self.tr
        f = self.cur
        stop = self.spin_stop.value() + 1
        if stop <= f + 1:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, f'Tracking would stop at frame {stop - 1}, which is not after this frame ({f}).\n\n'
                'Scrub to where it should stop and press "Stop at this frame", or press "to the end"; '
                'then come back here and press Track.')
            return
        if force_init or not np.isfinite(tr.CL[f]).all():
            if f not in self.lab_frames:
                QtWidgets.QMessageBox.information(
                    self, APP_NAME, 'Draw the body on this frame first: press "Draw the body here", draw the worm '
                    'from the head to the tail and press Enter.')
                return
            tr.set_anchors(self.lab_frames, self.lab_pts)
            try:
                tr.init_from_line(f, self.lab_pts[self.lab_frames.index(f)])
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, APP_NAME, str(e))
                return
        self.btn_play.setChecked(False)
        tr.set_anchors(self.lab_frames, self.lab_pts)      # bodies drawn by hand lead the line
        if tr.anchors:
            note = tr.apply_size(list(tr.anchors.items()))
            if note:
                self._prof_n = None
                self.statusBar().showMessage(note[0].upper() + note[1:] + '.', 15000)
        if len(self.lab_frames) >= 8 and getattr(self, '_prof_n', None) != len(self.lab_frames):
            # an uneven body: its width along the length is measured on the drawn bodies (as the
            # command-line tracker does), once per set of labels
            self.statusBar().showMessage('Measuring the body width on your drawn bodies…')
            QtWidgets.QApplication.processEvents()
            try:
                tr.learn_profile(dict(lab_frames=np.array(self.lab_frames, int), lab_pts=self.lab_pts))
                self._prof_n = len(self.lab_frames)
            except Exception:
                traceback.print_exc()
        if tr.anchors_skipped:
            self.statusBar().showMessage('Drawn bodies not used (far shorter than the others, check them): frames '
                                         + ', '.join(str(x) for x in tr.anchors_skipped), 15000)
        self.worker = TrackWorker(tr, f, stop)
        self.worker.progress.connect(self._track_progress)
        self.worker.done.connect(self._track_done)
        self.prog.setRange(f, stop - 1)
        self.b_track.setEnabled(False)
        self.b_stop.setEnabled(True)
        for b in (self.b_swap, self.b_retrack, self.b_clear):
            b.setEnabled(False)
        self.plot_timer.start()
        self.worker.start()

    def _track_progress(self, i, fps, small, mask, X):
        self.prog.setValue(i)
        rem = (self.prog.maximum() - i) / max(fps, 1e-3)
        self.lbl_status.setText(f'Tracking frame {i}  ({fps:.1f} fps, ~{rem / 60:.0f} min left)')
        self.cur = i
        for w in (self.slider, self.spin_frame):
            w.blockSignals(True)
            w.setValue(i)
            w.blockSignals(False)
        self.lbl_time.setText(f'{i / self.tr.fps:.2f} s')
        self._draw(small, mask if self.chk_mask.isChecked() else None, X, i)
        self._draw_label(i)          # a drawn body only on its own frame (it stayed on screen before)
        self.click_item.setData([], [])
        if self.plot_timer.elapsed() > 3000:
            self.plot_timer.restart()
            self._recompute()

    def stop_tracking(self):
        if self.worker is not None:
            self.worker.stop()

    def _track_done(self, last, err):
        self.b_track.setEnabled(True)
        self.b_stop.setEnabled(False)
        for b in (self.b_swap, self.b_retrack, self.b_clear):
            b.setEnabled(True)
        if err:
            QtWidgets.QMessageBox.critical(self, APP_NAME, err)
        else:
            self.lbl_status.setText(f'Tracked up to frame {last - 1}. Project autosaved.')
            self.save_project(quiet=True)
        self.worker = None
        self._recompute()
        self.set_frame(max(0, last - 1), force=True)

    # ---- corrections -------------------------------------------------------------------
    def swap_here(self):
        if not np.isfinite(self.tr.CL[self.cur]).all():
            return
        self.tr.swap_from(self.cur)
        self.lbl_status.setText(f'Head/tail swapped from frame {self.cur} on.')
        self._recompute()
        self.set_frame(self.cur, force=True)

    def _checked_identity(self):
        """Hand-checked frames and whether the track's head/tail are right there."""
        fr, ok = [], []
        if self.val_res is not None:
            idn = self.val_res['ident']
            for f, v in zip(self.val_frames, idn):
                if np.isfinite(v):
                    fr.append(int(f)); ok.append(bool(v))
        for f, p in zip(self.lab_frames, self.lab_pts):
            X = self.tr.CL[f].astype(float)
            if len(p) < 2 or not np.isfinite(X).all():
                continue
            d = lambda a, b: float(np.linalg.norm(a - b))
            fr.append(int(f))
            ok.append(d(X[0], p[0]) + d(X[-1], p[-1]) <= d(X[0], p[-1]) + d(X[-1], p[0]))
        return np.array(fr, int), np.array(ok, bool)

    def smooth_track(self):
        if self.tr is None or not np.isfinite(self.tr.CL[:, 0, 0]).any():
            return
        if self.worker is not None and self.worker.isRunning():
            return
        have = np.flatnonzero(np.isfinite(self.tr.CL[:, 0, 0]))
        if self.tr.nh is not None:          # the first frame of a track was fitted without the network
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                self.tr.refine_frame(int(have[0]))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        self.tr.smooth()
        self._recompute()
        self.set_frame(self.cur, force=True)
        if self.project_fn:
            self.save_project(quiet=True)
        self.statusBar().showMessage('The line was steadied over time; the measures are recalculated.', 6000)

    def fix_identity(self):
        if self.tr is None or self.validating or self.labelling:
            return
        self._update_validation()
        fr, ok = self._checked_identity()
        if len(fr) < 2:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No hand-checked frames yet. Run a '
                                              'validation round or label some frames first.')
            return
        n_bad = int((~ok).sum())
        if n_bad == 0:
            QtWidgets.QMessageBox.information(self, APP_NAME, f'Head and tail already agree with all '
                                                              f'{len(fr)} hand-checked frames.')
            return
        r = QtWidgets.QMessageBox.question(
            self, APP_NAME, f'{n_bad} of {len(fr)} hand-checked frames have head and tail the wrong way '
                            'round.\nExchange the labels in the stretches around them?')
        if r != QtWidgets.QMessageBox.Yes:
            return
        ranges = self.tr.fix_identity(fr, ok)
        self._recompute()
        self.set_frame(self.cur, force=True)
        if self.project_fn:
            self.save_project(quiet=True)
        fps = self.tr.fps
        txt = ', '.join(f'{a / fps:.0f}–{b / fps:.0f} s' for a, b in ranges)
        self.lbl_status.setText(f'Head/tail exchanged in {len(ranges)} stretches: {txt}. '
                                'Run a fresh validation round for an independent score.')

    def retrack_here(self):
        if self.cur not in self.lab_frames:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, 'Draw the body on this frame first ("Draw the body here"), then press this again.')
            return
        self.tr.clear_from(self.cur)
        self.start_tracking(force_init=True)

    def clear_here(self):
        r = QtWidgets.QMessageBox.question(self, APP_NAME,
                                           f'Delete the fit from frame {self.cur} to the end?')
        if r == QtWidgets.QMessageBox.Yes:
            self.tr.clear_from(self.cur)
            self._recompute()
            self.set_frame(self.cur, force=True)

    # ---- metrics and plots -------------------------------------------------------------
    def _pxmm(self):
        v = self.spin_pxmm.value()
        return v if v > 0 else None

    def _recompute(self):
        if self.tr is None:
            return
        width = 2 * (self.tr.R or 9.0) * SCALE
        self.M = MX.compute(self.tr.CL, self.tr.fps, self._pxmm(), width_px=width, ES=self.tr.ES, NC=self.tr.NC, AC=self.tr.AC, MC=self.tr.MC)
        self._add_dish(self.M)
        tracking = self.worker is not None and self.worker.isRunning()
        if not tracking and not self.search_edited and not getattr(self, '_search_loaded', False):
            self._detect_search()
        self._search_loaded = False
        self.M['search'] = MX.bouts_mask(self.search_bouts, self.tr.nfr)
        self._update_plots()
        self._update_table()
        self._update_search_ui(redraw=False)

    def _update_plots(self):
        if self.M is None:
            return
        M, t = self.M, np.arange(self.tr.nfr) / self.tr.fps
        u = M['unit']
        step = max(1, len(t) // 20000)
        sl = slice(None, None, step)
        self.curves['length'].setData(t[sl], M['length'][sl], connect='finite')
        self.plot_titles['length'].setText(f'Body length ({u})')
        for e in ('head', 'tail'):
            a = M[f'{e}_angle']
            self.curves[f'{e}_angle_all'].setData(t[sl], a[sl], connect='finite')
            self.curves[f'{e}_angle'].setData(t[sl], np.where(M[f'{e}_hidden'], np.nan, a)[sl])
        rel = self.chk_rel.isChecked()
        w = max(1, int(self.tr.fps / 2))
        for e in ('head', 'tail'):
            v = MX._nanmovmean(M[f'{e}_rel_speed' if rel else f'{e}_speed'], w)
            self.curves[f'{e}_speed'].setData(t[sl], np.where(M[f'{e}_hidden'], np.nan, v)[sl])
        self.curves['centroid_speed'].setData(t[sl], MX._nanmovmean(M['centroid_speed'], w)[sl])
        self.curves['centroid_speed'].setVisible(not rel)
        self.plot_titles['speed'].setText(f"Speed of head and tail relative to the body ({u}/s)" if rel
                                          else f"Speed of head, tail and body centre ({u}/s)")
        self.curves['quality'].setData(t[sl], self.tr.Q[sl, 0], connect='finite')
        ws = max(1, int(self.tr.fps / 2))
        st = np.where(M['head_hidden'] | M['tail_hidden'], np.nan, M['straightness'])
        self.curves['straight'].setData(t[sl], MX._nanmovmean(st, ws)[sl])
        self.curves['compact'].setData(t[sl], MX._nanmovmean(M['compactness'], ws)[sl])
        self.curves['coil'].setData(t[sl], MX._nanmovmean(M['coiling'], ws)[sl])
        self.curves['moved'].setData(t[sl], M['distance'][sl])
        self.plot_titles['moved'].setText(f'Distance moved so far ({u}): path of the body centre, ignoring trembling')
        self.curves['activity'].setData(t[sl], MX._nanmovmean(M['activity'], ws)[sl])
        self.curves['ident'].setData(t[sl], MX._nanmovmean(self.tr.PM.astype(float), w)[sl])
        for ln in self.event_lines:
            self.plots['ident'].removeItem(ln)
        self.event_lines = []
        for e in self.tr.events:
            ln = pg.InfiniteLine(e / self.tr.fps, pen=pg.mkPen((255, 140, 0), width=1.5))
            self.plots['ident'].addItem(ln)
            self.event_lines.append(ln)
        self._update_validation()
        # visibility strip (step curves need len(x) = len(y) + 1)
        st = max(1, len(t) // 5000)
        tt = t[::st]
        edges = np.r_[tt, tt[-1] + st / self.tr.fps] if len(tt) else tt
        hv = M['head_hidden'][::st] & M['valid'][::st]
        tv = M['tail_hidden'][::st] & M['valid'][::st]
        ex = MX.exclusion_mask(M, self._excl_mode(), self.excl_ranges)[::st] & M['valid'][::st]
        self.curves['head_vis'].setData(edges, np.where(hv, 2.0, 1.0))
        self.curves['tail_vis'].setData(edges, np.where(tv, 1.0, 0.0))
        self.curves['excl'].setData(edges, np.where(ex, 2.0, 0.0))

    def _excl_mode(self):
        return ['none', 'head', 'tail', 'either'][self.cmb_excl.currentIndex()]

    def _excluded(self):
        return MX.exclusion_mask(self.M, self._excl_mode(), self.excl_ranges)

    def _ensure_activity(self):
        """Projects tracked with an older version have no activity yet: measure it from the
        video in the background (a few minutes), then save it in the project."""
        tr = self.tr
        if tr is None or tr.bg is None:
            return
        tracked = np.isfinite(tr.CL[:, 0, 0])
        if tracked.sum() < 2 * tr.fps or (np.isfinite(tr.AC[tracked]).mean() > 0.5
                                          and np.isfinite(tr.MC[tracked, 0]).mean() > 0.5):
            return
        old = getattr(self, 'act_worker', None)
        if old is not None and old.isRunning():
            return
        self.act_worker = ActivityWorker(tr.activity_job())
        path = tr.path
        self.act_worker.progress.connect(lambda i, n: self.statusBar().showMessage(
            f'Measuring activity and distance moved from the outline… {100 * i // max(n, 1)} %'))

        def finished(ac, err):
            if self.tr is None or self.tr.path != path or ac is None:
                return
            self.tr.AC[:], self.tr.MC[:] = ac[0], ac[1]
            self._recompute()
            self.save_project(quiet=True)
            self.statusBar().showMessage('Activity and distance moved measured and saved in the project', 6000)
        self.act_worker.done.connect(finished)
        self.act_worker.start()

    def _manual(self):
        return MX.exclusion_mask(self.M, 'none', self.excl_ranges)

    # ---- stretches left out by hand ----------------------------------------------------
    def mark_exclusion(self):
        if self.tr is None:
            return
        if self.excl_start is None:
            self.excl_start = int(self.cur)
            self._update_excl_ui()
            self.statusBar().showMessage(f'Leaving out from frame {self.cur}: go to the last frame of the '
                                         'stretch and press the button (or X) again. Esc cancels.')
            return
        a, b = sorted((self.excl_start, int(self.cur)))
        self.excl_start = None
        merged = [a, b]                       # join with stretches it touches or overlaps
        keep = []
        for r in self.excl_ranges:
            if r[1] < merged[0] - 1 or r[0] > merged[1] + 1:
                keep.append(r)
            else:
                merged = [min(merged[0], r[0]), max(merged[1], r[1])]
        self.excl_ranges = sorted(keep + [merged])
        self._excl_changed(f'Left out frames {merged[0]}–{merged[1]} '
                           f'({(merged[1] - merged[0] + 1) / self.tr.fps:.1f} s)')

    def cancel_exclusion(self):
        if self.excl_start is not None:
            self.excl_start = None
            self._update_excl_ui()
            self.statusBar().showMessage('Cancelled', 3000)

    def remove_exclusion(self):
        if self.tr is None:
            return
        hit = [r for r in self.excl_ranges if r[0] <= self.cur <= r[1]]
        if not hit:
            self.statusBar().showMessage('The current frame is not in a stretch left out by hand '
                                         '(those are the grey bands on the plots).', 6000)
            return
        self.excl_ranges = [r for r in self.excl_ranges if r not in hit]
        self._excl_changed(f'Frames {hit[0][0]}–{hit[0][1]} are back in the analysis')

    def _excl_changed(self, msg):
        self._update_excl_ui()
        if self.M is not None:
            self._update_plots()
            self._update_table()
        self.save_project(quiet=True)
        self.statusBar().showMessage(msg, 6000)

    def _update_excl_ui(self):
        fps = self.tr.fps if self.tr is not None else 1.0
        if self.excl_start is None:
            self.b_ex.setText('Leave out from this frame…')
        else:
            self.b_ex.setText(f'…to this frame (from {self.excl_start})')
        n = len(self.excl_ranges)
        tot = sum(b - a + 1 for a, b in self.excl_ranges) / fps
        self.lbl_ex.setText('Left out by hand: nothing' if n == 0 else
                            f'Left out by hand: {n} stretch{"es" if n > 1 else ""}, {tot:.1f} s in total (' +
                            ', '.join(f'{a / fps:.0f}–{b / fps:.0f} s' for a, b in self.excl_ranges[:6]) +
                            ('…' if n > 6 else '') + ')')
        for item, plot in self.excl_bands:
            plot.removeItem(item)
        self.excl_bands = []
        bands = [(a / fps, (b + 1) / fps, (90, 90, 90, 55)) for a, b in self.excl_ranges]
        if self.excl_start is not None:
            bands.append((self.excl_start / fps, (self.excl_start + 1) / fps, (224, 82, 127, 160)))
        for a, b, col in bands:
            for key, plot in self.plots.items():
                it = pg.LinearRegionItem((a, b), movable=False, brush=pg.mkBrush(*col), pen=pg.mkPen(None))
                it.setZValue(-5)
                plot.addItem(it, ignoreBounds=True)
                self.excl_bands.append((it, plot))

    # ---- head exploration ------------------------------------------------------------------
    def _add_dish(self, M):
        """Distance of the body centre (and of the head) from the dish centre, as a fraction of
        the floor's radius (0 = centre, 1 = the inner wall), for the ring analysis."""
        tr = self.tr
        n = tr.nfr
        if tr.circle is None or not np.all(np.isfinite(np.asarray(tr.circle, float))):
            M['dish_r'] = M['dish_r_head'] = np.full(n, np.nan)
            M['dish_xy'] = np.full((n, 2), np.nan)
            M['rings'] = (self.res_tab.spin_rings.value(), self.res_tab.chk_equal.isChecked())
            M['loco'] = self.res_tab.loco_params()
            return
        P = np.asarray(tr.MC, float).copy()
        miss = ~np.isfinite(P[:, 0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            P[miss] = np.nanmean(tr.CL[miss], axis=1)          # older projects: centre of the line
        M['dish_r'] = MX.dish_radius_fraction(P, tr.circle, tr.wall)
        M['dish_r_head'] = MX.dish_radius_fraction(tr.CL[:, 0], tr.circle, tr.wall)
        M['dish_xy'] = MX.dish_xy(P, tr.circle, M['dish_r'])
        M['rings'] = (self.res_tab.spin_rings.value(), self.res_tab.chk_equal.isChecked())
        M['dish_c'] = (4.0 * float(tr.circle[0]) / M['k'], 4.0 * float(tr.circle[1]) / M['k'])
        M['loco'] = self.res_tab.loco_params()

    def _detect_search(self):
        if self.tr is None or self.M is None:
            return
        p = self.search_params
        b = MX.search_bouts(self.tr.CL, self.tr.fps, self.M['head_hidden'] | ~self.M['valid'],
                            p['rear_max'], p['head_min'], p['min_s'], p['gap_s'])
        self.search_bouts = [[a, c] for a, c in b]

    def _search_changed(self, msg='', edited=True):
        if edited:
            self.search_edited = True
        # join stretches that overlap or touch
        out = []
        for a, b in sorted([sorted(r) for r in self.search_bouts]):
            if out and a <= out[-1][1] + 1:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        self.search_bouts = out
        if self.M is not None:
            self.M['search'] = MX.bouts_mask(self.search_bouts, self.tr.nfr)
            self._update_table()
        self._update_search_ui()
        self.save_project(quiet=True)
        if msg:
            self.statusBar().showMessage(msg, 6000)
        self.set_frame(self.cur, force=True)

    def mark_search(self):
        if self.tr is None:
            return
        if self.search_start is None:
            self.search_start = int(self.cur)
            self._update_search_ui()
            self.statusBar().showMessage(f'Head exploration behavior from frame {self.cur}: go to the last frame of the '
                                         'stretch and press the button (or H) again. Esc cancels.')
            return
        a, b = sorted((self.search_start, int(self.cur)))
        self.search_start = None
        self.search_bouts.append([a, b])
        self._search_changed(f'Head exploration behavior marked at frames {a}–{b} ({(b - a + 1) / self.tr.fps:.1f} s)')

    def remove_search(self):
        if self.tr is None:
            return
        hit = [r for r in self.search_bouts if r[0] <= self.cur <= r[1]]
        if not hit:
            self.statusBar().showMessage('The current frame is not in a head-exploration stretch '
                                         '(the orange bands on the plots).', 6000)
            return
        self.search_bouts = [r for r in self.search_bouts if r not in hit]
        self._search_changed(f'Frames {hit[0][0]}–{hit[0][1]} are no longer head exploration behavior')

    def detect_search_dialog(self, _=None):
        if self.tr is None or self.M is None:
            return
        p = self.search_params
        d = QtWidgets.QDialog(self)
        d.setWindowTitle('Find head exploration behavior')
        fl = QtWidgets.QFormLayout(d)
        info = QtWidgets.QLabel('Head exploration behavior = the rear half of the body lies (almost) still while the head '
                                'tip moves about. Both are measured in body lengths per second, over about 2 s.')
        info.setWordWrap(True)
        fl.addRow(info)
        sp_rear = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=1, singleStep=0.005, value=p['rear_max'])
        sp_head = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=2, singleStep=0.005, value=p['head_min'])
        sp_min = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0.5, maximum=600, singleStep=0.5, value=p['min_s'])
        sp_gap = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0, maximum=60, singleStep=0.5, value=p['gap_s'])
        sp_min.setSuffix(' s')
        sp_gap.setSuffix(' s')
        fl.addRow('Rear half still: moves less than (body lengths/s)', sp_rear)
        fl.addRow('Head moving: tip covers more than (body lengths/s)', sp_head)
        fl.addRow('Shortest stretch', sp_min)
        fl.addRow('Join stretches closer than', sp_gap)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
                                        | QtWidgets.QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)

        def defaults():
            q = MX.SEARCH_DEFAULTS
            sp_rear.setValue(q['rear_max']); sp_head.setValue(q['head_min'])
            sp_min.setValue(q['min_s']); sp_gap.setValue(q['gap_s'])
        bb.button(QtWidgets.QDialogButtonBox.RestoreDefaults).clicked.connect(defaults)
        fl.addRow(bb)
        if self.search_edited:
            fl.insertRow(1, QtWidgets.QLabel('<b>The stretches you changed by hand will be replaced.</b>'))
        if not d.exec():
            return
        self.search_params = dict(rear_max=sp_rear.value(), head_min=sp_head.value(),
                                  min_s=sp_min.value(), gap_s=sp_gap.value())
        self._detect_search()
        self.search_edited = False
        self._search_changed(f'Head exploration behavior found again: {len(self.search_bouts)} stretches', edited=False)

    def _search_region_moved(self, item):
        k = self.search_items.index(item) if item in self.search_items else -1
        if k < 0 or k >= len(self.search_bouts):
            return
        a, b = item.getRegion()
        fps = self.tr.fps
        a, b = int(round(a * fps)), int(round(b * fps)) - 1
        a, b = max(0, a), min(self.tr.nfr - 1, max(a, b))
        if [a, b] == self.search_bouts[k]:
            return
        self.search_bouts[k] = [a, b]
        msg = f'Head exploration behavior now frames {a}–{b} ({(b - a + 1) / fps:.1f} s)'
        QtCore.QTimer.singleShot(0, lambda: self._search_changed(msg))   # not while the item is being dragged

    def _update_search_ui(self, redraw=True):
        fps = self.tr.fps if self.tr is not None else 1.0
        if self.search_start is None:
            self.b_srch.setText('Head exploration from this frame…')
        else:
            self.b_srch.setText(f'…to this frame (from {self.search_start})')
        n = len(self.search_bouts)
        tot = sum(b - a + 1 for a, b in self.search_bouts) / fps
        dur = (np.isfinite(self.tr.CL[:, 0, 0]).sum() / fps) if self.tr is not None else 0
        self.lbl_srch.setText('Head exploration behavior: none found' if n == 0 else
                              f'Head exploration behavior: {n} stretch{"es" if n > 1 else ""}, {tot:.1f} s'
                              + (f' ({100 * tot / dur:.0f} % of the tracked time)' if dur else '')
                              + (' · changed by hand' if self.search_edited else ' · found automatically'))
        p = self.plots['search']
        for it in self.search_items:
            p.removeItem(it)
        self.search_items = []
        for a, b in self.search_bouts:
            it = pg.LinearRegionItem((a / fps, (b + 1) / fps), movable=True,
                                     brush=pg.mkBrush(230, 120, 0, 150), pen=pg.mkPen((200, 90, 0), width=1.5),
                                     hoverBrush=pg.mkBrush(230, 120, 0, 210))
            it.setBounds((0, self.tr.nfr / fps) if self.tr is not None else None)
            it.sigRegionChangeFinished.connect(self._search_region_moved)
            p.addItem(it, ignoreBounds=True)
            self.search_items.append(it)
        if self.search_start is not None:
            it = pg.LinearRegionItem((self.search_start / fps, (self.search_start + 1) / fps), movable=False,
                                     brush=pg.mkBrush(224, 82, 127, 160), pen=pg.mkPen(None))
            p.addItem(it, ignoreBounds=True)
            self.search_items.append(it)

    def _sel(self):
        a0, a1 = self.region.getRegion()
        f = np.arange(self.tr.nfr) / self.tr.fps
        return (f >= a0) & (f <= a1)

    def _update_table(self):
        if self.M is None:
            return
        rows = MX.summarize(self.M, self._sel(), self.tr.fps, self._excluded(), self._manual())
        rows += MX.search_rows(self.search_bouts, self._sel() & ~self._manual(), self.M['valid'], self.tr.fps)
        rows += MX.locomotion_rows(self.M, self._sel() & ~self._manual(), self.tr.fps, self.res_tab.loco_params())
        rows += self.res_tab.ring_rows(self.M, self._sel() & ~self._manual())
        if self.val_res is not None:
            rows = rows + self.val_rows
        if self.tr.events:
            rows.append(('Automatic head/tail corrections', f'{len(self.tr.events)}',
                         'at ' + ', '.join(f'{e / self.tr.fps:.0f} s' for e in self.tr.events)))
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        self.table.resizeColumnToContents(1)
        a0, a1 = self.region.getRegion()
        cal = (f'{self.spin_pxmm.value():.2f} px/mm' if self._pxmm() else 'not calibrated (pixels)')
        self.res_tab.refresh(self.M, self._sel(), self._excluded(), self.tr.fps, rows,
                             os.path.basename(self.tr.path),
                             f'range {a0:.0f}–{a1:.0f} s · {self.cmb_excl.currentText().lower()} · {cal}',
                             manual=self._manual())

    def _on_region(self):
        a0, a1 = self.region.getRegion()
        for s, v in ((self.spin_a0, a0), (self.spin_a1, a1)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self._update_table()

    def _on_range_spin(self):
        self.region.setRegion((self.spin_a0.value(), self.spin_a1.value()))

    # ---- saving / export ---------------------------------------------------------------
    def save_project(self, _=None, quiet=False):
        if self.tr is None:
            return
        fn = self.project_fn
        if not quiet or not fn:
            fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save project', fn or '',
                                                          'Wriggle project (*.npz)')
            if not fn:
                return
        self.tr.save(fn, dict(px_per_mm=self.spin_pxmm.value(), dish_mm=self.spin_dish.value(),
                              exclusion=self.cmb_excl.currentIndex(),
                              excl_ranges=np.array(self.excl_ranges, int).reshape(-1, 2),
                              range=np.array(self.region.getRegion(), float),
                              val_frames=self.val_frames, val_head=self.val_head,
                              val_tail=self.val_tail,
                              lab_frames=self._lab_arrays()[0], lab_pts=self._lab_arrays()[1],
                              search_bouts=np.array(self.search_bouts, int).reshape(-1, 2),
                              search_edited=bool(self.search_edited),
                              search_params=json.dumps(self.search_params),
                              rings=self.res_tab.spin_rings.value(),
                              rings_equal=self.res_tab.chk_equal.isChecked(),
                              loco_params=json.dumps(self.res_tab.loco_params())))
        self.project_fn = fn
        self.statusBar().showMessage(f'Saved {fn}', 5000)

    def _default_out(self, suffix):
        return os.path.splitext(self.tr.path)[0] + suffix

    def export_csv(self):
        if self.M is None:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export per-frame CSV',
                                                      self._default_out('_wormtrack.csv'),
                                                      'CSV (*.csv)')
        if not fn:
            return
        M, tr = self.M, self.tr
        sel = self._sel() & M['valid'] & ~self._excluded()
        fr = np.flatnonzero(sel)
        k = self._pxmm() or 1.0
        u = M['unit']
        cols = [fr, fr / tr.fps, tr.CL[fr, 0, 0] / k, tr.CL[fr, 0, 1] / k,
                tr.CL[fr, -1, 0] / k, tr.CL[fr, -1, 1] / k]
        cols += [M[c][fr].astype(float) for c in MX.COLUMNS] + [tr.Q[fr, 0], tr.PM[fr]]
        units = {'length': u, 'head_angle': 'deg', 'tail_angle': 'deg', 'head_bend': 'deg',
                 'tail_bend': 'deg'}
        hdr = ['frame', 'time_s', f'head_x_{u}', f'head_y_{u}', f'tail_x_{u}', f'tail_y_{u}']
        for c in MX.COLUMNS:
            unit = units.get(c, f'{u}_s' if 'speed' in c else '')
            hdr.append(f'{c}_{unit}' if unit else c)
        hdr += ['fit_coverage', 'headtail_pattern_margin']
        # head exploration and where in the dish
        nr, eq = self.res_tab.spin_rings.value(), self.res_tab.chk_equal.isChecked()
        r = M.get('dish_r', np.full(tr.nfr, np.nan))
        ring = np.clip(np.searchsorted(MX.ring_edges(nr, eq), r, side='right'), 1, nr).astype(float)
        ring[~np.isfinite(r)] = np.nan
        lp = self.res_tab.loco_params()
        cols += [M.get('search', np.zeros(tr.nfr, bool))[fr].astype(float), r[fr], ring[fr],
                 np.where(np.isfinite(r), (r < lp['centre_frac']).astype(float), np.nan)[fr]]
        hdr += ['head_exploration', 'dist_from_dish_centre_frac', f'ring_of_{nr}', 'in_central_area']
        np.savetxt(fn, np.column_stack(cols), delimiter=',', header=','.join(hdr), comments='',
                   fmt='%.4g')
        self.statusBar().showMessage(f'Exported {len(fr)} frames to {fn}', 6000)

    # ---- tracking in pieces on several cores -------------------------------------------
    def track_split(self, _=None, jobs=None, ask=True, piece=None):
        import subprocess
        if self.split_proc is not None:                        # running: the button stops it
            r = QtWidgets.QMessageBox.question(
                self, APP_NAME, 'Stop the tracking? Finished pieces are kept: pressing the button again '
                'continues with the rest.') if ask else QtWidgets.QMessageBox.Yes
            if r == QtWidgets.QMessageBox.Yes and self.split_proc is not None:
                self._split_kill()
            return
        if self.tr is None or self.labelling or self.validating or (self.worker is not None and self.worker.isRunning()):
            return
        have = np.isfinite(self.tr.CL[:, 0, 0])
        if not have.any() or not bool(have[int(np.argmax(have)):].all()):
            QtWidgets.QMessageBox.information(
                self, APP_NAME, 'This needs a video that is already tracked to the end, because every piece starts '
                'from the existing line.\n\nTrack it once first: tick "Rough first track" for speed and press '
                '"Track from current frame".')
            return
        if not self.project_fn:
            self.save_project()
            if not self.project_fn:
                return
        ncpu = os.cpu_count() or 2
        if ask:
            nh = self.tr.nh or getattr(self, '_nh_keep', None)
            jobs, ok = QtWidgets.QInputDialog.getInt(
                self, APP_NAME, 'The whole video is tracked again in pieces that run side by side.\n'
                + ('Network: ' + self.lbl_net.text().replace('Network: ', '').split('. ')[0] if nh is not None
                   else 'No network is loaded: the outline alone is used.')
                + f'\nOutline threshold: {self.spin_thr.value():.2f}\n\n'
                f'This computer has {ncpu} processor cores. How many may be used?\n'
                '(Leave one or two free if you want to keep working on it.)', max(1, ncpu - 1), 1, ncpu)
            if not ok:
                return
        jobs = int(jobs or max(1, ncpu - 1))
        self.save_project(quiet=True)
        proj = self.project_fn
        nh = self.tr.nh or getattr(self, '_nh_keep', None)
        nets = [] if nh is None else ([nh.path] if isinstance(nh.path, str) else list(nh.path))
        self._split_out = os.path.splitext(proj)[0] + '.retracking.npz'
        self._split_log = os.path.splitext(proj)[0] + '.retracking_log.txt'
        open(self._split_log, 'w').close()
        frozen = getattr(sys, 'frozen', False)
        args = [sys.executable] + (['--tracksplit'] if frozen else ['-m', 'wormtrack', '--tracksplit']) + \
            ['--tracklog', self._split_log, proj, self.tr.path, '--networks'] + nets + \
            ['--jobs', str(max(2, jobs)), '--out', self._split_out] + (['--piece', str(piece)] if piece else [])
        env = dict(os.environ)
        kw = {}
        if not frozen:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        if sys.platform == 'win32':
            kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        else:
            kw['start_new_session'] = True         # so that Stop reaches the worker processes too
        self._split_ask = ask
        self._split_seen = 0
        self._split_t0 = time.time()
        self._split_stopped = False
        self.split_proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, **kw)
        self._set_enabled(False)
        self.b_split.setEnabled(True)
        self.b_split.setText('■ Stop the tracking on all cores')
        self.prog.setRange(0, 0)
        self.lbl_status.setText(f'Tracking in pieces on {max(2, jobs)} cores: starting…')
        self._split_timer = QtCore.QTimer(self)
        self._split_timer.timeout.connect(self._split_poll)
        self._split_timer.start(1500)

    def _split_kill(self):
        import signal, subprocess
        p = self.split_proc
        if p is None:
            return
        self._split_stopped = True
        try:
            if sys.platform == 'win32':
                subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def _split_poll(self):
        import re
        p = self.split_proc
        if p is None:
            return
        try:
            with open(self._split_log, encoding='utf-8', errors='replace') as f:
                lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        except OSError:
            lines = []
        if len(lines) > self._split_seen:
            self._split_seen = len(lines)
            self.lbl_status.setText('Tracking in pieces: ' + lines[-1])
            for ln in reversed(lines):
                m = re.search(r'\((\d+)/(\d+) done', ln)
                if m:
                    self.prog.setRange(0, int(m.group(2)))
                    self.prog.setValue(int(m.group(1)))
                    break
        code = p.poll()
        if code is None:
            return
        self._split_timer.stop()
        self.split_proc = None
        self._set_enabled(True)
        self.b_split.setText('⇉ Re-track on all cores…')
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        self._split_code = code
        tail = '\n'.join(lines[-8:])
        if code != 0 or not os.path.exists(self._split_out):
            self.lbl_status.setText('Tracking in pieces stopped.' if self._split_stopped else 'Tracking in pieces failed.')
            if self._split_ask and not self._split_stopped:
                QtWidgets.QMessageBox.warning(self, APP_NAME, 'Tracking in pieces did not finish.\n\n'
                                              f'Last lines of {self._split_log}:\n{tail}')
            return
        import shutil
        proj = self.project_fn
        shutil.copy2(proj, os.path.splitext(proj)[0] + '.before_retrack.npz')
        os.replace(self._split_out, proj)
        cur = self.cur
        self._load_project_file(proj, self.tr.path)
        self.set_frame(cur, force=True)
        mins = (time.time() - self._split_t0) / 60
        notes = [ln for ln in lines if ln.startswith(('head/tail set', 'pieces do NOT', 'network found', 'join at',
                                                       'drawn bodies NOT', 'uneven body'))]
        self.lbl_status.setText(f'Tracked again on several cores in {mins:.0f} min. Project saved.')
        if self._split_ask:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, f'The video was tracked again in {mins:.0f} min.\n\n' + '\n'.join(notes) +
                '\n\nNext: "Steady the line over time", then a fresh validation round.\n'
                'The project as it was before is kept as ' + os.path.basename(os.path.splitext(proj)[0] + '.before_retrack.npz') + '.')

    # ---- training on this computer -----------------------------------------------------
    def train_local(self, _=None, epochs=None, extra_args=(), ask=True):
        if self.train_proc is not None:                       # running: the button stops it
            r = QtWidgets.QMessageBox.question(self, APP_NAME, 'Stop the training? The best network so far is kept.') \
                if ask else QtWidgets.QMessageBox.Yes
            if r == QtWidgets.QMessageBox.Yes and self.train_proc is not None:
                self.train_proc.kill()
            return
        if self.tr is None or self.labelling or self.validating:
            return
        dev = training_device()
        if dev is None:
            QtWidgets.QMessageBox.warning(self, APP_NAME, 'PyTorch is not installed, so the network cannot be trained here.')
            return
        import glob
        have = np.isfinite(self.tr.CL[:, 0, 0])
        tracked = bool(have.any()) and bool(have[int(np.argmax(have)):].all()) and have.sum() >= 200
        mine = len(self.lab_frames) >= 8 and tracked and bool(self.project_fn)
        own = (os.path.splitext(os.path.basename(self.project_fn))[0] + '_pack_s2.npz') if self.project_fn else ''
        others = [f for f in glob.glob(os.path.join(TRAIN_DIR, '*_pack_s*.npz')) if os.path.basename(f) != own]
        if not mine and not others:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, 'Nothing to train on yet: the video has to be tracked to the end and at least 8 bodies '
                'drawn by hand (group 7, "Start labelling").')
            return
        if ask:
            what = {'cuda': 'the NVIDIA graphics card', 'mps': 'the Apple graphics processor',
                    'cpu': 'the processor only'}[dev]
            txt = (f'Training will use {what}.\n\n'
                   + ('This computer has no graphics card that PyTorch can use (or the installed PyTorch is the '
                      'processor-only one), so training will take very long, probably many hours. Google Colab is '
                      'the better way here: "Export for Google Colab…".\n\n' if dev == 'cpu' else '')
                   + f'This video: {len(self.lab_frames)} drawn bodies'
                   + ('' if mine else ' (not used: needs at least 8, and a track to the end)')
                   + f'; packs of other videos trained here before: {len(others)}.\n\nHow many epochs?')
            epochs, ok = QtWidgets.QInputDialog.getInt(self, APP_NAME, txt, 15, 1, 200)
            if not ok:
                return
        epochs = int(epochs or 15)
        self._train_args = (epochs, tuple(extra_args), ask)
        self.b_train.setEnabled(False)
        if mine:
            self.save_project(quiet=True)
            self.pack_worker = PackWorker(self.project_fn, self.tr.path, TRAIN_DIR)
            self.pack_worker.note.connect(lambda m: self.statusBar().showMessage(m))
            self.pack_worker.done.connect(self._train_start)
            self.statusBar().showMessage('Building the training pack from your labels (a few minutes)…')
            self.pack_worker.start()
        else:
            self._train_start('', '')

    def packs_from_folder(self, _=None, folder=None):
        if self.folder_worker is not None:                    # running: the button stops it
            self.folder_worker.stop = True
            self.b_train_folder.setText('Stopping after this video…')
            return
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(
                self, 'Folder with your finished projects (sub-folders are searched too)',
                os.path.dirname(self.project_fn) if self.project_fn else os.path.expanduser('~'))
        if not folder:
            return
        w = self.folder_worker = FolderPackWorker(folder, TRAIN_DIR)
        w.note.connect(lambda m: self.statusBar().showMessage(m))
        w.done.connect(self._packs_done)
        self.b_train.setEnabled(False)
        self.b_train_folder.setText('Stop building packs')
        self.statusBar().showMessage('Looking for labelled projects…')
        w.start()

    def _packs_done(self, report, err):
        self.folder_worker = None
        self.b_train.setEnabled(True)
        self.b_train_folder.setText('Add labels from a folder of projects…')
        self.statusBar().clearMessage()
        if err:
            QtWidgets.QMessageBox.warning(self, APP_NAME, err)
            return
        import glob
        n = len(glob.glob(os.path.join(TRAIN_DIR, '*_pack_s*.npz')))
        QtWidgets.QMessageBox.information(
            self, APP_NAME, report + f'\n\n{n} training pack(s) are now ready. "Train the network on this computer…" '
            'will use all of them.')

    def _train_start(self, _pack, err):
        import glob, shutil
        self.b_train.setEnabled(True)
        self.statusBar().clearMessage()
        if err:
            QtWidgets.QMessageBox.warning(self, APP_NAME, err)
            return
        epochs, extra, ask = self._train_args
        packs = sorted(glob.glob(os.path.join(TRAIN_DIR, '*_pack_s*.npz')))
        nh = self.tr.nh or getattr(self, '_nh_keep', None)
        start = None if nh is None else (nh.path if isinstance(nh.path, str) else list(nh.path)[0])
        out = TRAINED_NET
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if start and os.path.abspath(start) != os.path.abspath(out):
            # the result file starts as a copy of the network in use, so that it can only get better
            if os.path.exists(out):
                shutil.copy2(out, out.replace('.pt', '_previous.pt'))
            shutil.copy2(start, out)
        frozen = getattr(sys, 'frozen', False)
        self._train_log = os.path.join(TRAIN_DIR, 'training_log.txt')
        open(self._train_log, 'w').close()
        args = (['--train'] if frozen else ['-m', 'wormtrack', '--train']) + ['--trainlog', self._train_log] + packs + \
            ['--epochs', str(epochs), '--workers', '0' if frozen else '2', '--out', out] + \
            (['--resume', out] if os.path.exists(out) else []) + list(extra)
        p = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        if not frozen:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env.insert('PYTHONPATH', root + os.pathsep + env.value('PYTHONPATH', ''))
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(TRAIN_DIR)
        p.finished.connect(self._train_finished)
        self.train_proc = p
        self._train_seen = 0
        self._train_best = ''
        self._train_timer = QtCore.QTimer(self)
        self._train_timer.timeout.connect(self._train_poll)
        self._train_timer.start(2000)
        self.b_train.setText('Stop training')
        self.lbl_lab.setText(f'Training on {len(packs)} pack(s), {epochs} epochs: starting '
                             '(the synthetic worms are drawn first)…')
        p.start(sys.executable, args)

    def _train_poll(self):
        try:
            with open(self._train_log, encoding='utf-8', errors='replace') as f:
                lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        except OSError:
            return
        if len(lines) <= self._train_seen:
            return
        self._train_seen = len(lines)
        for ln in lines:
            if 'best so far' in ln or ln.startswith('starting network'):
                self._train_best = ln
        self.lbl_lab.setText('Training: ' + lines[-1])

    def _train_finished(self, code=0, _status=None):
        self._train_timer.stop()
        self._train_poll()
        self.train_proc = None
        self.b_train.setText('Train the network on this computer…')
        self._lab_status()
        try:
            with open(self._train_log, encoding='utf-8', errors='replace') as f:
                tail = '\n'.join(f.read().splitlines()[-6:])
        except OSError:
            tail = ''
        self._train_code = code
        if os.path.exists(TRAINED_NET) and self.tr is not None:
            self.load_network(path=TRAINED_NET, quiet=True)
        if not self._train_args[2]:
            return
        if code != 0:
            QtWidgets.QMessageBox.warning(
                self, APP_NAME, 'Training stopped before the end.'
                + (f' The best network so far is in {TRAINED_NET}.' if os.path.exists(TRAINED_NET) else '')
                + f'\n\nLast lines of {self._train_log}:\n{tail}')
        else:
            QtWidgets.QMessageBox.information(
                self, APP_NAME, 'Training finished.\n\n' + (self._train_best or tail) +
                f'\n\nThe network is saved as {TRAINED_NET} and is now loaded. It is used for frames tracked from '
                'now on: re-track the video, then validate.\nNote: a network file lying next to a video takes '
                'priority for that video.')

    def export_colab(self):
        if self.tr is None:
            return
        have = np.isfinite(self.tr.CL[:, 0, 0])
        if not have.any():
            QtWidgets.QMessageBox.information(
                self, APP_NAME, 'Draw the body first: press "Draw the body here", draw the worm from the head '
                'to the tail and press Enter. Colab starts tracking from that frame.')
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Where to put the folder "Wriggle_Colab" (your Google Drive folder, or any folder you then upload)')
        if not folder:
            return
        self.save_project(quiet=True)
        dest = folder if os.path.basename(folder.rstrip('/\\')) == 'Wriggle_Colab' else os.path.join(folder, 'Wriggle_Colab')
        nh = self.tr.nh or getattr(self, '_nh_keep', None)
        nets = [] if nh is None else ([nh.path] if isinstance(nh.path, str) else list(nh.path))
        first = int(np.argmax(have))
        tracked = bool(have[first:].all()) and have.sum() >= 200     # tracked on from where the head was set
        pack = len(self.lab_frames) >= 8 and tracked
        self.b_colab.setEnabled(False)
        self.colab_worker = ColabExportWorker(dest, self.project_fn, self.tr.path, nets, pack)
        self.colab_worker.note.connect(lambda m: self.statusBar().showMessage(m))

        def finished(report, err):
            self.b_colab.setEnabled(True)
            self.statusBar().clearMessage()
            if err:
                QtWidgets.QMessageBox.warning(self, APP_NAME, err)
                return
            todo = ('The video is already tracked, so Colab re-tracks it on all cores (about half an hour).'
                    if tracked else
                    'The video is not tracked yet, so Colab tracks it frame by frame from the frame where '
                    'you drew the body (roughly 3 frames per second).')
            QtWidgets.QMessageBox.information(
                self, APP_NAME, f'Written to {dest}:\n\n{report}\n\n'
                '1. Put the folder Wriggle_Colab into your Google Drive (skip this if it is already there).\n'
                '2. Open Wriggle_Colab.ipynb from that folder in Google Colab, choose a GPU runtime and run the cells.\n'
                '3. The results appear in the Drive folder Wriggle: the tracked project' +
                (' and the trained network' if pack else '') + '.\n\n' + todo)
        self.colab_worker.done.connect(finished)
        self.colab_worker.start()

    def about_text(self):
        try:
            import torch
            tv = f'PyTorch {torch.__version__}'
        except Exception:
            tv = 'PyTorch not installed (tracking works from the outline only)'
        return (f'<h3>{APP_NAME} {APP_VERSION}</h3><p>{APP_TAGLINE}.</p>'
                f'<p>Python {sys.version.split()[0]} · OpenCV {cv2.__version__} · {tv}</p>'
                f'<p><a href="{APP_URL}">{APP_URL}</a><br>© Gergely Szarka · MIT licence</p>')

    def show_about(self):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f'About {APP_NAME}')
        box.setIconPixmap(theme.logo_pixmap(96))
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(self.about_text())
        box.exec()

    def export_summary(self):
        if self.M is None:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export summary CSV',
                                                      self._default_out('_wormtrack_summary.csv'),
                                                      'CSV (*.csv)')
        if not fn:
            return
        a0, a1 = self.region.getRegion()
        rows = [('Video', os.path.basename(self.tr.path), ''),
                ('Range start', f'{a0:.2f}', 's'), ('Range end', f'{a1:.2f}', 's'),
                ('Exclusion', self.cmb_excl.currentText(), ''),
                ('Left out by hand', f'{sum(b - a + 1 for a, b in self.excl_ranges) / self.tr.fps:.2f}', 's')]
        rows += MX.summarize(self.M, self._sel(), self.tr.fps, self._excluded(), self._manual())
        rows += MX.search_rows(self.search_bouts, self._sel() & ~self._manual(), self.M['valid'], self.tr.fps)
        rows += [('Head exploration behavior stretches', '; '.join(f'{a / self.tr.fps:.1f}-{(b + 1) / self.tr.fps:.1f}'
                                                         for a, b in self.search_bouts), 's')]
        rows += MX.locomotion_rows(self.M, self._sel() & ~self._manual(), self.tr.fps, self.res_tab.loco_params())
        rows += self.res_tab.ring_rows(self.M, self._sel() & ~self._manual())
        if self.val_res is not None:
            rows += self.val_rows
        with open(fn, 'w', encoding='utf-8') as fh:
            fh.write('measure,value,unit\n')
            for r in rows:
                fh.write(','.join(f'"{x}"' for x in r) + '\n')
        self.statusBar().showMessage(f'Saved {fn}', 6000)

    def export_video(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export overlay video',
                                                      self._default_out('_wormtrack.mp4'),
                                                      'MP4 (*.mp4)')
        if not fn:
            return
        a0, a1 = self.region.getRegion()
        f0, f1 = int(a0 * self.tr.fps), int(a1 * self.tr.fps) + 1
        self.vw_worker = ExportVideoWorker(self.tr.path, self.tr.CL.copy(), self.tr.fps,
                                           self.tr.size, f0, f1, fn)
        self.vw_worker.progress.connect(lambda k, n: (self.prog.setRange(0, n),
                                                      self.prog.setValue(k)))
        self.vw_worker.done.connect(lambda e: QtWidgets.QMessageBox.critical(self, APP_NAME, e)
                                    if e else self.statusBar().showMessage(f'Saved {self.vw_worker.out}', 6000))
        self.vw_worker.start()

    def keyPressEvent(self, ev):
        k = ev.key()
        if self.tr is None:
            return super().keyPressEvent(ev)
        if self.labelling:
            if k in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self._lab_done()
            elif k == QtCore.Qt.Key_Backspace:
                self._lab_undo()
            elif k == QtCore.Qt.Key_S:
                self._lab_skip()
            return
        if self.validating and k == QtCore.Qt.Key_Backspace:
            self.val_undo()
            return
        if self.validating and k == QtCore.Qt.Key_Space:
            return                          # Space moves the view in validation (LabelMouse)
        if k == QtCore.Qt.Key_Right:
            self.set_frame(self.cur + (10 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1))
        elif k == QtCore.Qt.Key_Left:
            self.set_frame(self.cur - (10 if ev.modifiers() & QtCore.Qt.ShiftModifier else 1))
        elif k == QtCore.Qt.Key_Space:
            self.btn_play.toggle()
        elif k == QtCore.Qt.Key_X:
            self.mark_exclusion()
        elif k == QtCore.Qt.Key_H:
            self.mark_search()
        elif k == QtCore.Qt.Key_Escape and self.excl_start is not None:
            self.cancel_exclusion()
        elif k == QtCore.Qt.Key_Escape and self.search_start is not None:
            self.search_start = None
            self._update_search_ui()
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev):
        if self.batch is not None and (self.batch.running() or any(it['status'] == 'queued' for it in self.batch.items)):
            r = QtWidgets.QMessageBox.question(self, APP_NAME, 'Videos of the batch are still being tracked or waiting. '
                                               'Stop them and close?\n(What is tracked so far is kept: start the batch on '
                                               'the same folder again and they carry on.)')
            if r != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
            self.batch.stop_all(ask=False)
        if getattr(self, 'split_proc', None) is not None:
            r = QtWidgets.QMessageBox.question(self, APP_NAME, 'The video is being tracked on several cores. Stop it and '
                                               'close? (Finished pieces are kept.)')
            if r != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
            self._split_timer.stop()
            self._split_kill()
        if getattr(self, 'train_proc', None) is not None:
            r = QtWidgets.QMessageBox.question(self, APP_NAME, 'The network is being trained. Stop the training and '
                                               'close? (The best network so far is kept.)')
            if r != QtWidgets.QMessageBox.Yes:
                ev.ignore()
                return
            self._train_args = self._train_args[:2] + (False,)
            self.train_proc.kill()
            self.train_proc.waitForFinished(3000)
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        if getattr(self, 'act_worker', None) is not None and self.act_worker.isRunning():
            self.act_worker.stop()
            self.act_worker.wait(3000)
        if getattr(self, 'esw', None) is not None and self.esw.isRunning():
            self.esw.stop()
            self.esw.wait(3000)
        if self.tr is not None and np.isfinite(self.tr.CL[:, 0, 0]).any() and self.project_fn:
            self.save_project(quiet=True)
        super().closeEvent(ev)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--version' in argv:
        print(f'{APP_NAME} {APP_VERSION}')
        return 0
    if '--tracksplit' in argv:                # used by "Re-track on all cores"
        rest = argv[argv.index('--tracksplit') + 1:]
        if '--tracklog' in rest:
            k = rest.index('--tracklog')
            log = open(rest[k + 1], 'a', buffering=1, encoding='utf-8')
            sys.stdout = sys.stderr = log
            rest = rest[:k] + rest[k + 2:]
        from .cli import main as cli_main
        sys.argv = ['wormtrack.cli'] + rest
        try:
            cli_main()
        except SystemExit as e:
            if e.code not in (None, 0):
                print(e.code)
                return 1
        except BaseException:
            traceback.print_exc()
            return 1
        return 0
    if '--devcheck' in argv:                  # compare the GPU (MPS / CUDA) with the CPU for WormNet
        from wormnet.devcheck import main as dc_main
        return dc_main(argv[argv.index('--devcheck') + 1:])
    if '--train' in argv:                     # used by "Train the network on this computer"
        rest = argv[argv.index('--train') + 1:]
        if '--trainlog' in rest:
            k = rest.index('--trainlog')
            log = open(rest[k + 1], 'a', buffering=1, encoding='utf-8')
            sys.stdout = sys.stderr = log
            rest = rest[:k] + rest[k + 2:]
        from wormnet.train import main as train_main
        sys.argv = ['wormnet.train'] + rest
        try:
            train_main()
        except BaseException:
            traceback.print_exc()
            return 1
        return 0
    if '--selftest' in argv:
        from .selftest import run_selftest
        log = argv[argv.index('--log') + 1] if '--log' in argv and argv.index('--log') + 1 < len(argv) else None
        return run_selftest(log, keep='--keep' in argv)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    theme.apply_theme(app)
    splash = None
    if '--no-splash' not in argv:
        splash = theme.Splash(APP_NAME, APP_TAGLINE, f'Version {APP_VERSION}')
        splash.show()
        splash.play(500)
        splash.step('Building the window…')
    w = MainWindow()
    w.show()
    if splash is not None:
        QtCore.QTimer.singleShot(1400, splash.close)
    from .updater import check_disabled
    if not check_disabled(argv):              # in the background, a little after the start
        QtCore.QTimer.singleShot(2500, lambda: w.updater.check())
    args = [a for a in argv if not a.startswith('--')]
    if args and os.path.exists(args[0]) and args[0].endswith('.npz'):
        w._load_project_file(args[0])
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
