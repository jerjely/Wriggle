"""Built-in self-test: writes a small synthetic worm video with known ground truth, tracks it,
checks the result against the truth, runs the measurements and opens the window offscreen.
Used by the installer builds (a failing self-test stops the release) and available to users:

    Wriggle --selftest --log selftest.log          (python -m wormtrack --selftest from source)

Exit code 0 = all checks passed, 1 = at least one failed."""
import os
import shutil
import sys
import tempfile
import time
import traceback

N_FRAMES = 80


class _Log:
    def __init__(self, path=None):
        self.f = open(path, 'w', encoding='utf-8', buffering=1) if path else None

    def __call__(self, msg):
        try:
            print(str(msg), flush=True)
        except Exception:
            pass
        if self.f:
            self.f.write(str(msg) + '\n')


def run_selftest(log_path=None, keep=False):
    log = _Log(log_path)
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from . import __version__
    frozen = bool(getattr(sys, 'frozen', False))
    log(f'Wriggle {__version__} self-test | Python {sys.version.split()[0]} | {sys.platform} | frozen={frozen}')
    root = tempfile.mkdtemp(prefix='wriggle_selftest_')
    results, ctx = [], dict(root=root, frozen=frozen)

    def step(name, fn):
        t0 = time.time()
        try:
            note = fn(ctx, log)
            results.append((name, True))
            log(f'[PASS] {name} ({time.time() - t0:.1f} s)' + (f' - {note}' if note else ''))
        except Exception as e:
            results.append((name, False))
            log(f'[FAIL] {name}: {type(e).__name__}: {e}\n{traceback.format_exc()}')

    try:
        step('imports', _imports)
        step('synthetic video written and read back', _video)
        step('background, dish and first fit', _setup)
        step('tracking against the known truth', _track)
        step('measurements', _measure)
        step('project saved and loaded', _project)
        step('overlay video export', _overlay)
        step('network (PyTorch) loaded and used for tracking', _network)
        step('window, Results and Compare tabs, CSV export', _gui)
    finally:
        if keep:
            log(f'files kept in {root}')
        else:
            shutil.rmtree(root, ignore_errors=True)
    bad = [n for n, ok in results if not ok]
    log('SELFTEST OK' if not bad else 'SELFTEST FAILED: ' + '; '.join(bad))
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------
def _imports(ctx, log):
    import numpy, scipy, cv2, skimage, PySide6, pyqtgraph
    note = (f'numpy {numpy.__version__}, scipy {scipy.__version__}, OpenCV {cv2.__version__}, '
            f'scikit-image {skimage.__version__}, PySide6 {PySide6.__version__}, pyqtgraph {pyqtgraph.__version__}')
    try:
        import torch
        ctx['torch'] = torch.__version__
        note += f', PyTorch {torch.__version__}'
    except Exception as e:
        ctx['torch'] = None
        note += f', PyTorch missing ({type(e).__name__}: {e})'
    return note


def _video(ctx, log):
    import cv2
    from .demo import make_demo_video
    fn, truth = make_demo_video(os.path.join(ctx['root'], 'selftest_worm.avi'), n_frames=N_FRAMES,
                                fps=10.0, speed=2.0, travel=0.4)
    cap = cv2.VideoCapture(fn)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, f = cap.read()
    cap.release()
    assert ok and f is not None and f.shape[:2] == (1944, 2592), 'the video cannot be read back'
    assert n == N_FRAMES, f'{n} frames in the file instead of {N_FRAMES}'
    ctx.update(video=fn, truth=truth)
    return f'{os.path.basename(fn)}, {n} frames, {os.path.getsize(fn) / 1e6:.0f} MB'


def _setup(ctx, log):
    import numpy as np
    from .tracker import Tracker
    tr = Tracker(ctx['video'])
    tr.build_background()
    cx, cy, r = [4 * float(v) for v in tr.circle]
    assert abs(cx - 1308) < 80 and abs(cy - 956) < 80 and 800 < r < 980, f'dish not found: {cx:.0f}, {cy:.0f}, r {r:.0f}'
    X, q = tr.init_at(0, head_xy_full=ctx['truth'][0, 0])
    assert np.isfinite(X).all() and q[0] > 0.9, f'first fit poor (coverage {q[0]:.2f})'
    ctx['tr'] = tr
    return f'dish radius {r:.0f} px, body half width {4 * tr.R:.0f} px, coverage {q[0]:.2f}'


def _track(ctx, log):
    import numpy as np
    tr, GT = ctx['tr'], ctx['truth']
    t0 = time.time()
    tr.track(0, tr.nfr, every=1)
    fps = tr.nfr / (time.time() - t0)
    ok = np.isfinite(tr.CL[:, 0, 0])
    assert ok.all(), f'only {ok.sum()} of {len(ok)} frames tracked'
    width = 8 * tr.R
    eh = np.linalg.norm(tr.CL[:, 0] - GT[:, 0], axis=1)
    et = np.linalg.norm(tr.CL[:, -1] - GT[:, -1], axis=1)
    swapped = int((np.linalg.norm(tr.CL[:, 0] - GT[:, -1], axis=1) < eh).sum())
    Lt = np.linalg.norm(np.diff(GT, axis=1), axis=2).sum(1)
    Lm = np.linalg.norm(np.diff(tr.CL, axis=1), axis=2).sum(1)
    lerr = float(np.median(np.abs(Lm / Lt - 1)))
    note = (f'{fps:.1f} frames/s; head error median {np.median(eh):.0f} px, tail {np.median(et):.0f} px '
            f'(body width {width:.0f} px); within one body width: head {100 * np.mean(eh < width):.0f}%, '
            f'tail {100 * np.mean(et < width):.0f}%; head/tail swapped in {swapped} frames; length error {100 * lerr:.1f}%')
    assert swapped == 0, note
    assert np.mean(eh < width) >= 0.9 and np.mean(et < width) >= 0.9, note
    assert lerr < 0.08, note
    return note


def _measure(ctx, log):
    import numpy as np
    from . import metrics as MX
    tr, GT = ctx['tr'], ctx['truth']
    pxmm = 2 * 0.445 * 1944 / 90.0                     # the drawn dish is 90 mm across
    M = MX.compute(tr.CL, tr.fps, pxmm, width_px=8 * tr.R, ES=tr.ES, NC=tr.NC)
    T = MX.compute(GT[:, np.linspace(0, GT.shape[1] - 1, tr.npts).round().astype(int)], tr.fps, pxmm, width_px=8 * tr.R)
    for k in MX.COLUMNS:
        assert k in M and len(M[k]) == tr.nfr, f'measure {k} missing'
    dl = float(np.nanmedian(np.abs(M['length'] - T['length'])))
    ds = float(np.nanmedian(np.abs(M['straightness'] - T['straightness'])))
    dc = float(np.nanmedian(np.abs(M['coiling'] - T['coiling'])))
    note = (f'length {np.nanmedian(M["length"]):.1f} mm (true {np.nanmedian(T["length"]):.1f}); median error: '
            f'length {dl:.2f} mm, straightness {ds:.3f}, coiling {dc:.3f} turns')
    assert 45 < np.nanmedian(M['length']) < 65 and dl < 4 and ds < 0.08 and dc < 0.15, note
    rows = MX.summarize(M, np.ones(tr.nfr, bool), tr.fps)
    assert len(rows) > 10, 'summary too short'
    # where in the dish: the synthetic worm stays inside the dish floor
    r = MX.dish_radius_fraction(np.nanmean(tr.CL, axis=1), tr.circle, tr.wall)
    occ, n = MX.ring_occupancy(r, np.isfinite(r), 5)
    assert n > 0.9 * tr.nfr and abs(occ.sum() - 100) < 1e-6 and np.nanmax(r) < 1.2, f'ring analysis: {occ}, max r {np.nanmax(r):.2f}'
    bouts = MX.search_bouts(tr.CL, tr.fps, M['head_hidden'])
    for a, b in bouts:
        assert 0 <= a <= b < tr.nfr
    note += f'; dish: median {100 * np.nanmedian(r):.0f} % of the radius; head exploration {len(bouts)} stretch(es)'
    ctx.update(M=M, pxmm=pxmm)
    return note


def _project(ctx, log):
    import numpy as np
    from .tracker import Tracker
    tr = ctx['tr']
    fn = os.path.join(ctx['root'], 'selftest_worm_wormtrack.npz')
    tr.save(fn, dict(px_per_mm=ctx['pxmm'], dish_mm=90.0, exclusion=0, range=np.array([0.0, tr.nfr / tr.fps])))
    tr2, extra = Tracker.load(fn, ctx['video'])
    assert np.allclose(tr2.CL, tr.CL, equal_nan=True) and abs(float(extra['px_per_mm']) - ctx['pxmm']) < 1e-6
    ctx['project'] = fn
    return f'{os.path.getsize(fn) / 1e3:.0f} kB'


def _overlay(ctx, log):
    import cv2
    from .export import write_overlay
    tr = ctx['tr']
    out = write_overlay(ctx['video'], tr.CL, tr.fps, tr.size, 0, 30, os.path.join(ctx['root'], 'overlay.mp4'))
    cap = cv2.VideoCapture(out)
    ok, f = cap.read()
    cap.release()
    assert ok and f.shape[1] == tr.size[0], 'the overlay video cannot be read back'
    return f'{os.path.basename(out)}, {os.path.getsize(out) / 1e3:.0f} kB'


def _network(ctx, log):
    """An untrained network of the real size: checks that PyTorch works inside the app and that
    the tracker runs with a network loaded (what the network says is of course meaningless)."""
    import numpy as np
    if ctx.get('torch') is None:
        if ctx['frozen'] and not os.environ.get('WRIGGLE_SELFTEST_NO_TORCH'):
            raise RuntimeError('PyTorch is missing from the installed app')
        return 'skipped: PyTorch is not installed (the app then tracks from the outline only)'
    import torch
    from wormnet.model import WormNet
    from .tracker import Tracker
    torch.manual_seed(0)
    net = WormNet(24)
    fn = os.path.join(ctx['root'], 'wormnet_selftest.pt')
    torch.save(dict(state=net.state_dict(), meta=dict(scale=2, crop=576, Rw=18.0, base=24)), fn)
    tr, _ = Tracker.load(ctx['project'], ctx['video'])
    tr.load_network(fn)
    t0 = time.time()
    tr.track(0, 8, every=1)
    assert np.isfinite(tr.CL[:8]).all() and np.isfinite(tr.NC[1:8]).all(), 'tracking with a network failed'
    return f'device {tr.nh.dev}, {7 / (time.time() - t0):.1f} frames/s with the network'


def _gui(ctx, log):
    import numpy as np
    from PySide6 import QtWidgets
    from . import theme
    from .app import MainWindow, APP_VERSION
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    theme.apply_theme(app)
    assert not theme.app_icon().isNull(), 'app icon missing'
    assert os.path.exists(os.path.join(theme.RES, 'icon_256.png')), 'icon file missing from the app'
    w = MainWindow()
    w.resize(1400, 900)
    w.show()

    def settle(n=20):
        for _ in range(n):
            app.processEvents()
    w._load_project_file(ctx['project'], ctx['video'])
    settle()
    assert w.tr is not None and w.M is not None, 'project did not open in the window'
    w.set_frame(40)
    settle()
    assert APP_VERSION in w.about_text(), 'About does not show the version'
    w.tabs.setCurrentIndex(1)
    w.res_tab.spin_bin.setValue(5)
    settle()
    assert w.res_tab.summary.rowCount() > 10 and w.res_tab.bins.rowCount() >= 1, 'Results tab is empty'
    w.cmp_tab.add_current()
    D = dict(np.load(ctx['project'], allow_pickle=True))
    for k, (a, b, g) in enumerate([(0, 4, 'a'), (4, 8, 'b'), (2, 6, 'b')]):
        D['range'] = np.array([float(a), float(b)])
        fn = os.path.join(ctx['root'], f'copy{k}_wormtrack.npz')
        np.savez_compressed(fn, **D)
        w.cmp_tab._add(fn, group=g)
    w.cmp_tab.recs[0]['group'] = 'a'
    w.cmp_tab._fill()
    w.tabs.setCurrentIndex(2)
    settle()
    assert len(w.cmp_tab.recs) == 4, 'Compare tab did not take the recordings'
    out = {}
    orig = QtWidgets.QFileDialog.getSaveFileName
    try:
        for name, fn_call in (('frames.csv', w.export_csv), ('summary.csv', w.export_summary)):
            path = os.path.join(ctx['root'], name)
            QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, _p=path, **k: (_p, ''))
            fn_call()
            out[name] = os.path.getsize(path)
            assert out[name] > 200, f'{name} is empty'
    finally:
        QtWidgets.QFileDialog.getSaveFileName = orig
    shot = os.path.join(ctx['root'], 'window.png')
    img = w.grab().toImage()
    # Judged on the picture itself, not on the size of the PNG: a window drawn mostly in flat
    # colours (as on a headless Windows build machine without fonts) compresses to a small file.
    assert not img.isNull() and img.width() >= 400 and img.height() >= 300, \
        f'window could not be drawn (picture {img.width()}x{img.height()})'
    img.save(shot)
    small = img.scaled(200, 150).convertToFormat(img.Format.Format_RGB32)
    ptr = small.constBits()
    px = np.frombuffer(ptr, np.uint8, count=small.sizeInBytes()).reshape(small.height(), -1)[:, :small.width() * 4]
    px = px.reshape(small.height(), small.width(), 4)[..., :3].astype(float)
    ncol = len(np.unique((px // 16).reshape(-1, 3), axis=0))
    assert px.std() > 3 and ncol >= 8, (f'window drawn blank (picture {img.width()}x{img.height()}, '
                                        f'{ncol} colours, contrast {px.std():.1f})')
    shot_note = f'window picture {img.width()}x{img.height()}, {os.path.getsize(shot) / 1e3:.0f} kB, {ncol} colours'
    w.project_fn = None                               # nothing to save on close
    w.close()
    settle()
    return (f'version {APP_VERSION}; frames.csv {out["frames.csv"] / 1e3:.0f} kB, '
            f'summary.csv {out["summary.csv"] / 1e3:.0f} kB; {shot_note}')
