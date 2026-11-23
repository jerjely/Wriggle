"""Makes the README screenshots (docs/screenshots/*.jpg) from a synthetic worm video, so no
real recording is shown. The video is written and tracked once in the work folder (about
five minutes), then the window is drawn offscreen.

    python tools/make_screenshots.py [work folder]
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['HOME'] = os.environ['USERPROFILE'] = os.path.join(ROOT, 'build', 'shot_home')   # no saved settings
os.makedirs(os.environ['HOME'], exist_ok=True)

import numpy as np
from PySide6 import QtGui, QtWidgets

from wormtrack import theme
from wormtrack.app import MainWindow
from wormtrack.demo import make_demo_video
from wormtrack.tracker import Tracker

WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, 'build', 'demo')
OUT = os.path.join(ROOT, 'docs', 'screenshots')
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
video, proj, truth_fn = (os.path.join(WORK, n) for n in ('worm01.avi', 'worm01_wormtrack.npz', 'worm01_truth.npy'))
PXMM = 2 * 0.445 * 1944 / 90.0

if not (os.path.exists(video) and os.path.exists(truth_fn)):
    print('writing the synthetic video…')
    _, GT = make_demo_video(video)
    np.save(truth_fn, GT)
GT = np.load(truth_fn)
if not os.path.exists(proj):
    print('tracking it…')
    tr = Tracker(video)
    tr.build_background()
    tr.init_at(0, head_xy_full=GT[0, 0])
    tr.track(0, tr.nfr, every=1)
    tr.save(proj, dict(px_per_mm=PXMM, dish_mm=90.0, exclusion=0, range=np.array([0.0, tr.nfr / tr.fps])))

app = QtWidgets.QApplication(sys.argv[:1])
theme.apply_theme(app)
w = MainWindow()
w.resize(1400, 900)
w.show()


def settle(n=30):
    for _ in range(n):
        app.processEvents()


def shot(name):
    settle()
    w.statusBar().clearMessage()
    settle(3)
    img = w.grab().toImage().convertToFormat(QtGui.QImage.Format_RGB888)
    img.save(os.path.join(OUT, name), 'JPG', 90)
    print('wrote', name, img.width(), 'x', img.height())


def zoom(frame, margin=45):
    """Fits the worm of this frame into the video view."""
    P = w.tr.CL[frame] / 4.0
    c, ext = (P.min(0) + P.max(0)) / 2, np.ptp(P, axis=0) / 2 + margin
    r = w.vb.viewRect()
    k = r.height() / max(r.width(), 1)
    half = max(ext[0], ext[1] / k)
    w.vb.setRange(xRange=(c[0] - half, c[0] + half), yRange=(c[1] - half * k, c[1] + half * k), padding=0)


w._load_project_file(proj, video)
settle()
w.set_frame(560)
zoom(560)
shot('01_tracking.jpg')

# validation: "click" the true head and tail on 40 random frames
QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
w.spin_nval.setValue(40)
w.toggle_validation()
k = 0
while w.validating:
    f = w.cur
    if k == 12:
        w._val_click(GT[f, 0])
        shot('02_validation.jpg')
        w._val_click(GT[f, -1])
    else:
        w._val_click(GT[f, 0] + np.random.default_rng(f).normal(0, 6, 2))
        w._val_click(GT[f, -1] + np.random.default_rng(f + 1).normal(0, 6, 2))
    k += 1
settle()

# labelling: draw the body along the true midline on one frame
w.spin_nlab.setValue(10)
w.toggle_labelling()
f = w.cur
w._lab_add_stroke(GT[f, ::4].astype(float) / 4.0)
w._draw_label(f)
shot('03_labelling.jpg')
w.toggle_labelling()
settle()

w.set_frame(560)
w.tabs.setCurrentIndex(1)
w.res_tab.spin_bin.setValue(30)
shot('04_results.jpg')

D = dict(np.load(proj, allow_pickle=True))
ranges = [(0, 70, 'control'), (10, 75, 'control'), (5, 65, 'control'), (15, 80, 'control'),
          (85, 145, 'treated'), (90, 150, 'treated'), (80, 140, 'treated'), (95, 155, 'treated')]
for k, (a, b, g) in enumerate(ranges):
    D['range'] = np.array([float(a), float(b)])
    fn = os.path.join(WORK, f'worm{k + 1:02d}_demo_wormtrack.npz')
    np.savez_compressed(fn, **D)
    w.cmp_tab._add(fn, name=f'worm{k + 1:02d}', group=g)
w.cmp_tab._fill()
names = [w.cmp_tab.cmb.itemText(i) for i in range(w.cmp_tab.cmb.count())]
w.cmp_tab.cmb.setCurrentIndex([i for i, n in enumerate(names) if 'oiling' in n][0])
w.tabs.setCurrentIndex(2)
shot('05_compare.jpg')
w.project_fn = None
