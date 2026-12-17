"""Results tab (statistics of one recording) and Compare tab (several recordings)."""
import json, os
import numpy as np

from . import groupstats as GS
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from . import metrics as MX

# key, label, unit kind ('len' = px or mm, 'speed' = px/s or mm/s)
KEYS = [
    ('duration', 'Duration analysed', 's'),
    ('activity', 'Activity, median', '% of body/s'),
    ('active', 'Time active', '%'),
    ('distance', 'Distance moved', 'len'),
    ('distance_rate', 'Distance moved per minute', 'len/min'),
    ('head_seen', 'Head tip seen', '%'),
    ('tail_seen', 'Tail tip seen', '%'),
    ('length', 'Body length, median', 'len'),
    ('straightness', 'Straightness, median', '0-1'),
    ('compactness', 'Compactness, median', '0-1'),
    ('coiling', 'Coiling, median', 'turns'),
    ('head_speed', 'Head speed, median', 'speed'),
    ('tail_speed', 'Tail speed, median', 'speed'),
    ('head_rel_speed', 'Head speed relative to body, median', 'speed'),
    ('tail_rel_speed', 'Tail speed relative to body, median', 'speed'),
    ('centroid_speed', 'Centroid speed, median', 'speed'),
    ('head_angle', '|Head angle|, median', 'deg'),
    ('tail_angle', '|Tail angle|, median', 'deg'),
    ('head_sweeps', 'Head sweeps (>20°)', '/min'),
    ('tail_sweeps', 'Tail sweeps (>20°)', '/min'),
    ('avg_speed', 'Average speed', 'unit/s'),
    ('freezing', 'Freezing time movement ratio', '%'),
    ('moving', 'Movement time ratio', '%'),
    ('rapid', 'Rapid movement time ratio', '%'),
    ('ang_vel', 'Average angular velocity', '°/s'),
    ('meandering', 'Meandering', '°/unit'),
    ('thigmotaxis', 'Thigmotaxis (mean distance from the dish centre)', 'unit'),
    ('thigmotaxis_pct', 'Thigmotaxis (mean distance from the dish centre)', '% of radius'),
    ('centre_time', 'Time in the central area', '%'),
    ('fractal_dim', 'Fractal dimension', ''),
    ('entropy', 'Entropy of turning (H2)', 'bits'),
    ('searching', 'Head exploration behavior', '%'),
    ('search_rate', 'Head exploration behavior, bouts', '/min'),
    ('centre_dist', 'Distance from the dish centre, median', '% of radius'),
    ('ring_inner', 'Time in the centre ring', '%'),
    ('ring_outer', 'Time in the outer ring', '%'),
]
LABEL = {k: l for k, l, _ in KEYS}


def unit_of(kind, u):
    return {'len': u, 'speed': f'{u}/s', 'len/min': f'{u}/min', 'unit/s': f'{u}/s', 'unit': u,
            '°/unit': f'°/{u}'}.get(kind, kind)


def _med(x, m):
    x = np.asarray(x, float)[m]
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def key_values(M, sel, fps, exclude=None, manual=None):
    """The main measures of one recording (or one time bin) as numbers."""
    s0 = sel & M['valid']
    sa = s0 & ~manual if manual is not None else s0          # activity needs no tips
    s = s0 & ~exclude if exclude is not None else s0
    hv, tv = s & ~M['head_hidden'], s & ~M['tail_hidden']
    both = hv & tv
    n0, n = int(s0.sum()), int(s.sum())
    v = dict(duration=n / fps,
             head_seen=100 * float((~M['head_hidden'][s0]).mean()) if n0 else np.nan,
             tail_seen=100 * float((~M['tail_hidden'][s0]).mean()) if n0 else np.nan,
             length=_med(M['length'], both), straightness=_med(M['straightness'], both),
             compactness=_med(M['compactness'], s), coiling=_med(M['coiling'], s),
             head_speed=_med(M['head_speed'], hv), tail_speed=_med(M['tail_speed'], tv),
             head_rel_speed=_med(M['head_rel_speed'], hv), tail_rel_speed=_med(M['tail_rel_speed'], tv),
             centroid_speed=_med(M['centroid_speed'], s),
             head_angle=_med(np.abs(M['head_angle']), hv), tail_angle=_med(np.abs(M['tail_angle']), tv))
    for nm in ('head', 'tail'):
        a = np.where(s, M[f'{nm}_angle'], np.nan)
        v[f'{nm}_sweeps'] = len(MX.sweeps(a, fps)) / (n / fps) * 60 if n > fps else np.nan
    act = np.asarray(M['activity'], float)[sa]
    act = act[np.isfinite(act)]
    v['activity'] = float(np.median(act)) if len(act) else np.nan
    v['active'] = float(100 * np.mean(act > MX.ACTIVE_ABOVE)) if len(act) else np.nan
    dist, _ = MX.distance_in(M, sa)
    v['distance'] = dist
    v['distance_rate'] = dist / (sa.sum() / fps) * 60 if sa.sum() > fps else np.nan
    v['frames'] = n
    # head exploration and where in the dish: like activity, these need no tips
    ns = int(sa.sum())
    srch = M.get('search')
    if srch is not None and ns:
        v['searching'] = 100.0 * float(srch[sa].mean())
        starts = np.flatnonzero(np.diff(np.r_[0, srch.astype(int)]) == 1)
        v['search_rate'] = float(sa[starts].sum()) / (ns / fps) * 60 if ns > fps else np.nan
    else:
        v['searching'] = v['search_rate'] = np.nan
    r = M.get('dish_r')
    if r is not None and ns:
        nr, eq = M.get('rings', (5, False))
        occ, k = MX.ring_occupancy(r, sa, nr, eq)
        rr = np.asarray(r, float)[sa]
        rr = rr[np.isfinite(rr)]
        v['centre_dist'] = 100.0 * float(np.median(np.minimum(rr, 1.0))) if len(rr) else np.nan
        v['ring_inner'], v['ring_outer'] = (float(occ[0]), float(occ[-1])) if k else (np.nan, np.nan)
    else:
        v['centre_dist'] = v['ring_inner'] = v['ring_outer'] = np.nan
    lo = MX.locomotion(M, sa, fps, M.get('loco'))
    for k in ('avg_speed', 'freezing', 'moving', 'rapid', 'ang_vel', 'meandering', 'thigmotaxis',
              'thigmotaxis_pct', 'centre_time', 'fractal_dim', 'entropy'):
        v[k] = float(lo.get(k, np.nan))
    return v


def load_light(fn):
    """Read a Wriggle project without opening its video."""
    D = np.load(fn, allow_pickle=True)
    CL, fps = D['CL'], float(D['fps'])
    R = float(D['R']) if np.isfinite(D['R']) else 9.0
    px = float(D['px_per_mm']) if 'px_per_mm' in D.files else 0.0
    M = MX.compute(CL, fps, px if px > 0 else None, width_px=2 * R * 4,
                   ES=D['ES'] if 'ES' in D.files else None, NC=D['NC'] if 'NC' in D.files else None,
                   AC=D['AC'] if 'AC' in D.files else None, MC=D['MC'] if 'MC' in D.files else None)
    if 'circle' in D.files and np.all(np.isfinite(np.asarray(D['circle'], float))):
        P = np.asarray(D['MC'], float).copy() if 'MC' in D.files else np.full((len(CL), 2), np.nan)
        miss = ~np.isfinite(P[:, 0])
        with np.errstate(invalid='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                P[miss] = np.nanmean(CL[miss], axis=1)
        wall = np.atleast_1d(D['wall']).astype(float) if 'wall' in D.files else np.array([np.nan])
        M['dish_r'] = MX.dish_radius_fraction(P, D['circle'], wall if np.all(np.isfinite(wall)) else None)
        M['rings'] = (int(D['rings']) if 'rings' in D.files else 5,
                      bool(D['rings_equal']) if 'rings_equal' in D.files else False)
        M['dish_c'] = (4.0 * float(D['circle'][0]) / M['k'], 4.0 * float(D['circle'][1]) / M['k'])
    lp = dict(MX.LOCO_DEFAULTS)
    if 'loco_params' in D.files:
        try:
            lp.update(json.loads(str(D['loco_params'])))
        except Exception:
            pass
    M['loco'] = lp
    if 'search_bouts' in D.files:
        bouts = np.asarray(D['search_bouts'], int).reshape(-1, 2)
    else:
        p = dict(MX.SEARCH_DEFAULTS)
        if 'search_params' in D.files:
            try:
                p.update(json.loads(str(D['search_params'])))
            except Exception:
                pass
        bouts = MX.search_bouts(CL, fps, M['head_hidden'] | ~M['valid'], **p)
    M['search'] = MX.bouts_mask(bouts, len(CL))
    t = np.arange(len(CL)) / fps
    a0, a1 = (float(D['range'][0]), float(D['range'][1])) if 'range' in D.files else (0.0, t[-1])
    mode = ['none', 'head', 'tail', 'either'][int(D['exclusion'])] if 'exclusion' in D.files else 'none'
    sel = (t >= a0) & (t <= a1)
    manual = D['excl_ranges'] if 'excl_ranges' in D.files else None
    vals = key_values(M, sel, fps, MX.exclusion_mask(M, mode, manual), MX.exclusion_mask(M, 'none', manual))
    if manual is not None and len(manual):
        mode = f'{mode} + {len(manual)} stretch{"es" if len(manual) > 1 else ""} left out by hand'
    name = os.path.basename(fn).replace('_wormtrack.npz', '').replace('.npz', '')
    return dict(path=fn, name=name, group='', unit=M['unit'], vals=vals, range=(a0, a1), exclusion=mode)


def _table(headers):
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setAlternatingRowColors(True)
    return t


def _fmt(x):
    if x is None or not np.isfinite(x):
        return '–'
    return f'{x:.0f}' if abs(x) >= 100 else (f'{x:.1f}' if abs(x) >= 10 else f'{x:.2f}')


# ------------------------------------------------------------------------------------------
class ResultsTab(QtWidgets.QWidget):
    HIST = [('length', 'Body length', 'len', 'both'), ('straightness', 'Straightness', '0-1', 'both'),
            ('compactness', 'Compactness', '0-1', 'all'), ('coiling', 'Coiling', 'turns', 'all'),
            ('head_speed', 'Head speed', 'speed', 'head'), ('tail_speed', 'Tail speed', 'speed', 'tail'),
            ('head_angle', 'Head angle', 'deg', 'head'), ('tail_angle', 'Tail angle', 'deg', 'tail')]
    BINS = ['distance', 'avg_speed', 'activity', 'active', 'freezing', 'moving', 'ang_vel', 'meandering', 'searching',
            'thigmotaxis_pct', 'centre_time', 'centre_dist', 'ring_outer', 'length', 'straightness',
            'compactness', 'coiling', 'head_speed', 'tail_speed', 'centroid_speed', 'head_angle', 'head_seen', 'tail_seen']

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.state = None
        lay = QtWidgets.QVBoxLayout(self)
        self.lbl = QtWidgets.QLabel('Open a recording on the Tracking tab.')
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.summary = _table(['Measure', 'Value', 'Unit'])
        self.summary.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        top.addWidget(self.summary)
        self.gw = pg.GraphicsLayoutWidget()
        self.hplots = {}
        for k, (key, title, kind, who) in enumerate(self.HIST):
            p = self.gw.addPlot(row=k // 4, col=k % 4)
            p.setMouseEnabled(x=False, y=False)
            p.setMenuEnabled(False)
            p.showGrid(y=True, alpha=0.15)
            p.getAxis('left').enableAutoSIPrefix(False)
            if k % 4 == 0:
                p.setLabel('left', '% of time')
            self.hplots[key] = p
        top.addWidget(self.gw)
        dish = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(dish)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(QtWidgets.QLabel('<b>Where in the dish</b> (body centre; rings from the centre to the wall)'))
        rr = QtWidgets.QHBoxLayout()
        rr.addWidget(QtWidgets.QLabel('Rings'))
        self.spin_rings = QtWidgets.QSpinBox(minimum=2, maximum=20, value=5)
        self.spin_rings.setToolTip('Number of rings from the dish centre to the inner wall (as in a Sholl analysis).')
        rr.addWidget(self.spin_rings)
        self.chk_equal = QtWidgets.QCheckBox('equal area')
        self.chk_equal.setToolTip('Off: rings of equal width. On: rings of equal area, so an animal wandering at '
                                  'random would spend the same time in each.')
        rr.addWidget(self.chk_equal)
        rr.addStretch(1)
        dl.addLayout(rr)
        # locomotion endpoints from the path of the body centre
        lg = QtWidgets.QGridLayout()
        self.sp_dt = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=30, singleStep=0.5, suffix=' s')
        self.sp_dt.setToolTip('The path of the body centre is sampled this often for speed classes, turning, '
                              'meandering, fractal dimension and entropy.')
        self.sp_frz = QtWidgets.QDoubleSpinBox(decimals=4, minimum=0.0001, maximum=1, singleStep=0.001)
        self.sp_frz.setToolTip('Freezing: the body centre moves slower than this, in body lengths per second. '
                               'Below it the direction of movement is not used (it would only be noise).')
        self.sp_rap = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=5, singleStep=0.01)
        self.sp_rap.setToolTip('Rapid movement: faster than this, in body lengths per second.')
        self.sp_ctr = QtWidgets.QSpinBox(minimum=5, maximum=95, singleStep=5, suffix=' % of the radius')
        self.sp_ctr.setToolTip('The central area: a circle around the dish centre with this share of the floor radius '
                               '(50 % = a quarter of the floor area).')
        for j, (t, w) in enumerate((('Path sampled every', self.sp_dt), ('Freezing below (body lengths/s)', self.sp_frz),
                                    ('Rapid above (body lengths/s)', self.sp_rap), ('Central area: radius', self.sp_ctr))):
            lg.addWidget(QtWidgets.QLabel(t), j, 0)
            lg.addWidget(w, j, 1)
        dl.addLayout(lg)
        self.set_loco(MX.LOCO_DEFAULTS)
        for w in (self.sp_dt, self.sp_frz, self.sp_rap, self.sp_ctr):
            w.valueChanged.connect(self._rings_changed)
        for w in (self.spin_rings, self.chk_equal):
            (w.valueChanged if w is self.spin_rings else w.toggled).connect(self._rings_changed)
        self.dw = pg.GraphicsLayoutWidget()
        self.pring = self.dw.addPlot(row=0, col=0)
        self.pring.setMouseEnabled(x=False, y=False)
        self.pring.setMenuEnabled(False)
        self.pring.setLabel('left', '% of time')
        self.pring.setLabel('bottom', 'ring (1 = centre)')
        self.pring.showGrid(y=True, alpha=0.15)
        self.pmap = self.dw.addPlot(row=1, col=0)
        self.pmap.setAspectLocked(True)
        self.pmap.setMouseEnabled(x=False, y=False)
        self.pmap.setMenuEnabled(False)
        self.pmap.hideAxis('left')
        self.pmap.hideAxis('bottom')
        self.pmap.invertY(True)
        dl.addWidget(self.dw, 1)
        top.addWidget(dish)
        top.setSizes([480, 820, 330])
        lay.addWidget(top, 3)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('Over time, in bins of'))
        self.spin_bin = QtWidgets.QSpinBox(minimum=5, maximum=3600, value=60)
        self.spin_bin.setSuffix(' s')
        self.spin_bin.valueChanged.connect(lambda: self.refresh())
        row.addWidget(self.spin_bin)
        row.addStretch(1)
        b = QtWidgets.QPushButton('Export this table (CSV)…')
        b.clicked.connect(self.export_bins)
        row.addWidget(b)
        lay.addLayout(row)
        self.bins = _table(['Time'])
        lay.addWidget(self.bins, 2)

    def refresh(self, M=None, sel=None, exclude=None, fps=None, rows=None, name=None, note='', manual=None):
        if M is not None:
            self.state = dict(M=M, sel=sel, exclude=exclude, fps=fps, rows=rows, name=name, note=note,
                              manual=manual)
        st = self.state
        if st is None:
            return
        M, sel, exc, fps, u = st['M'], st['sel'], st['exclude'], st['fps'], st['M']['unit']
        self.lbl.setText(f"<b>{st['name']}</b> &nbsp; {st['note']}")
        self.summary.setRowCount(len(st['rows']))
        for r, row in enumerate(st['rows']):
            for c, v in enumerate(row):
                self.summary.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))
        self.summary.resizeColumnToContents(1)
        s = sel & M['valid'] & ~exc
        who = dict(all=s, head=s & ~M['head_hidden'], tail=s & ~M['tail_hidden'],
                   both=s & ~M['head_hidden'] & ~M['tail_hidden'])
        for key, title, kind, w in self.HIST:
            p = self.hplots[key]
            p.clear()
            x = np.asarray(M[key], float)[who[w]]
            x = x[np.isfinite(x)]
            cond = {'both': 'both tips seen', 'head': 'head tip seen', 'tail': 'tail tip seen', 'all': 'all frames'}[w]
            p.setTitle(f'{title} ({unit_of(kind, u)})<br><span style="color:#56637a">{cond}, n = {len(x)}</span>', size='9pt')
            if len(x) < 5:
                continue
            lo, hi = (0, 1) if kind == '0-1' else np.percentile(x, [0.5, 99.5])
            if hi <= lo:
                hi = lo + 1
            h, e = np.histogram(x, bins=40, range=(lo, hi))
            p.addItem(pg.BarGraphItem(x0=e[:-1], x1=e[1:], height=100 * h / len(x),
                                      brush=(70, 130, 200), pen=pg.mkPen('w', width=0.5)))
            p.addItem(pg.InfiniteLine(np.median(x), pen=pg.mkPen((200, 60, 40), width=1.5)))
        self._draw_dish(M, sel & ~st['manual'] if st.get('manual') is not None else sel)
        # per time bin
        t = np.arange(len(sel)) / fps
        fr = np.flatnonzero(sel)
        heads = ['Time (s)', 'Frames analysed'] + [f'{LABEL[k].replace(", median", "")} ({unit_of(dict((a, c) for a, b, c in KEYS)[k], u)})'
                                                    for k in self.BINS]
        self.bins.setColumnCount(len(heads))
        self.bins.setHorizontalHeaderLabels(heads)
        self.bin_rows = []
        if len(fr):
            w = self.spin_bin.value()
            a0, a1 = t[fr[0]], t[fr[-1]]
            for b0 in np.arange(a0, a1, w):
                m = sel & (t >= b0) & (t < b0 + w)
                v = key_values(M, m, fps, exc, st.get('manual'))
                self.bin_rows.append([f'{b0:.0f}–{min(b0 + w, a1):.0f}', str(v['frames'])] + [_fmt(v[k]) for k in self.BINS])
        self.bins.setRowCount(len(self.bin_rows))
        for r, row in enumerate(self.bin_rows):
            for c, v in enumerate(row):
                self.bins.setItem(r, c, QtWidgets.QTableWidgetItem(v))
        self.bins.resizeColumnsToContents()
        self.bin_heads = heads

    def set_rings(self, n, equal):
        for w in (self.spin_rings, self.chk_equal):
            w.blockSignals(True)
        self.spin_rings.setValue(int(n))
        self.chk_equal.setChecked(bool(equal))
        for w in (self.spin_rings, self.chk_equal):
            w.blockSignals(False)

    def loco_params(self):
        return dict(dt=self.sp_dt.value(), freeze_below=self.sp_frz.value(), rapid_above=self.sp_rap.value(),
                    centre_frac=self.sp_ctr.value() / 100.0)

    def set_loco(self, p):
        ws = (self.sp_dt, self.sp_frz, self.sp_rap, self.sp_ctr)
        for w in ws:
            w.blockSignals(True)
        self.sp_dt.setValue(float(p['dt']))
        self.sp_frz.setValue(float(p['freeze_below']))
        self.sp_rap.setValue(float(p['rapid_above']))
        self.sp_ctr.setValue(int(round(100 * float(p['centre_frac']))))
        for w in ws:
            w.blockSignals(False)

    def _rings_changed(self, *_):
        w = self.win
        if getattr(w, 'M', None) is not None and getattr(w, 'tr', None) is not None:
            w.M['rings'] = (self.spin_rings.value(), self.chk_equal.isChecked())
            w.M['loco'] = self.loco_params()
            w._update_table()                # the summary (here and on the Tracking tab) has the rings
            w.save_project(quiet=True)

    def ring_rows(self, M, sel):
        """Summary rows: share of time in each ring, by the body centre."""
        r = M.get('dish_r')
        if r is None or not np.isfinite(np.asarray(r, float)[sel & M['valid']]).any():
            return []
        n, eq = self.spin_rings.value(), self.chk_equal.isChecked()
        occ, k = MX.ring_occupancy(r, sel & M['valid'], n, eq)
        e = MX.ring_edges(n, eq)
        rr = np.asarray(r, float)[sel & M['valid']]
        rr = rr[np.isfinite(rr)]
        rows = [('Distance from the dish centre, median', f'{100 * np.median(np.minimum(rr, 1)):.0f}',
                 '% of the radius (100 = wall)')]
        for j in range(n):
            rows.append((f'Time in ring {j + 1} of {n}' + (' (centre)' if j == 0 else ' (wall)' if j == n - 1 else ''),
                         f'{occ[j]:.1f}', f'% · {100 * e[j]:.0f}–{100 * e[j + 1]:.0f} % of radius'))
        return rows

    def _draw_dish(self, M, sel):
        self.pring.clear()
        self.pmap.clear()
        r = M.get('dish_r')
        if r is None:
            return
        s = sel & M['valid']
        n, eq = self.spin_rings.value(), self.chk_equal.isChecked()
        occ, k = MX.ring_occupancy(r, s, n, eq)
        self.pring.setTitle(f'Time in each ring, n = {k} frames', size='9pt')
        if k:
            self.pring.addItem(pg.BarGraphItem(x=np.arange(1, n + 1), height=occ, width=0.8,
                                               brush=(70, 130, 200), pen=pg.mkPen('w', width=0.5)))
            self.pring.getAxis('bottom').setTicks([[(j + 1, str(j + 1)) for j in range(n)]])
        xy = M.get('dish_xy')
        if xy is None:
            return
        P = np.asarray(xy, float)[s]
        P = P[np.isfinite(P).all(1)]
        if len(P):
            H, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=80, range=[[-1.15, 1.15], [-1.15, 1.15]])
            H = np.log1p(H)
            img = pg.ImageItem(H)
            img.setLookupTable(pg.colormap.get('inferno').getLookupTable(nPts=256))
            img.setLevels((0, max(H.max(), 1e-6)))
            img.setRect(QtCore.QRectF(-1.15, -1.15, 2.3, 2.3))
            self.pmap.addItem(img)
        th = np.linspace(0, 2 * np.pi, 200)
        for j, e in enumerate(MX.ring_edges(n, eq)[1:]):
            c = pg.PlotCurveItem(e * np.cos(th), e * np.sin(th),
                                 pen=pg.mkPen((255, 255, 255, 220 if j == n - 1 else 120), width=1.5 if j == n - 1 else 1))
            self.pmap.addItem(c)
        cf = self.sp_ctr.value() / 100.0
        self.pmap.addItem(pg.PlotCurveItem(cf * np.cos(th), cf * np.sin(th),
                                           pen=pg.mkPen((90, 200, 255), width=1.5, style=QtCore.Qt.DashLine)))
        self.pmap.setRange(xRange=(-1.15, 1.15), yRange=(-1.15, 1.15), padding=0)
        self.pmap.setTitle('Where the body centre was (brighter = longer); blue dashes: central area', size='9pt')

    def export_bins(self):
        if self.state is None:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export table', f"{self.state['name']}_bins.csv", 'CSV (*.csv)')
        if fn:
            with open(fn, 'w', encoding='utf-8') as fh:
                fh.write(','.join(f'"{h}"' for h in self.bin_heads) + '\n')
                for row in self.bin_rows:
                    fh.write(','.join(f'"{v}"' for v in row) + '\n')


def _swatch(colour, n=14):
    pm = QtGui.QPixmap(n, n)
    pm.fill(QtGui.QColor(colour))
    return QtGui.QIcon(pm)


def find_projects(dirs):
    """(path, group) for every Wriggle project in the folders and their sub-folders. Backups and leftovers
    from split tracking are skipped. The group is the name of the chosen folder."""
    out, seen = [], set()
    for d in dirs:
        d = os.path.abspath(d)
        grp = os.path.basename(d.rstrip(os.sep))
        for root, subs, files in os.walk(d):
            subs[:] = sorted(x for x in subs if not x.startswith('.') and not x.endswith('_parts'))
            for f in sorted(files):
                if not f.endswith('_wormtrack.npz') or f.startswith('.'):
                    continue
                fn = os.path.join(root, f)
                if fn not in seen:
                    seen.add(fn)
                    out.append((fn, grp))
    return out


# ------------------------------------------------------------------------------------------
# colour-blind-safe defaults (Okabe-Ito, then a few more)
GROUP_COLOURS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#56B4E9', '#F0E442', '#000000',
                 '#999999', '#882255', '#44AA99', '#117733']


class CompareTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.recs = []
        self.gorder = []      # group names in the order chosen by the user
        self.gcolour = {}     # group name -> '#rrggbb'
        self._busy = False
        lay = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel('Add tracked recordings (their project files), or whole folders: with "Add folders…" '
                                'you can pick several at once and each folder name becomes the group. Each one is summarised with the analysis '
                                'range, exclusion setting and calibration saved in its project. Type a group name '
                                '(for example control / treated) in the Group column to compare groups.')
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (('Add recordings…', self.add_files), ('Add folders…', self.add_folders),
                         ('Add the open recording', self.add_current),
                         ('Remove selected', self.remove_selected), ('Save list…', self.save_list),
                         ('Load list…', self.load_list), ('Export table (CSV)…', self.export_csv),
                         ('Export statistics (CSV)…', self.export_stats)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget(0, 2 + len(KEYS))
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemChanged.connect(self._edited)
        split.addWidget(self.table)
        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bottom)
        left = QtWidgets.QVBoxLayout()
        self.cmb = QtWidgets.QComboBox()
        for k, l, _ in KEYS:
            self.cmb.addItem(l, k)
        self.cmb.setCurrentIndex(6)
        self.cmb.currentIndexChanged.connect(self.replot)
        left.addWidget(QtWidgets.QLabel('Measure to plot'))
        left.addWidget(self.cmb)
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(QtWidgets.QLabel('Test'))
        self.cmb_test = QtWidgets.QComboBox()
        for text, mode in (('Automatic (normality check)', 'auto'), ('Parametric', 'parametric'),
                           ('Non-parametric', 'nonparametric')):
            self.cmb_test.addItem(text, mode)
        self.cmb_test.setToolTip('Automatic: parametric tests (Welch t-test; ANOVA + Tukey, or Welch ANOVA + Games–Howell) '
                                 'when every group passes Shapiro–Wilk, otherwise Mann–Whitney or Kruskal–Wallis + Dunn (Holm).')
        self.cmb_test.currentIndexChanged.connect(self.replot)
        trow.addWidget(self.cmb_test, 1)
        left.addLayout(trow)
        self.stats = QtWidgets.QTextBrowser()      # a label clips wrapped text; this scrolls when long
        self.stats.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.stats.setStyleSheet('QTextBrowser { background: transparent; }')
        self.stats.setMinimumHeight(190)
        left.addWidget(self.stats)
        left.addSpacing(8)
        left.addWidget(QtWidgets.QLabel('Groups (drag or ▲▼ to reorder, double-click for colour)'))
        self.glist = QtWidgets.QListWidget()
        self.glist.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.glist.setDefaultDropAction(QtCore.Qt.MoveAction)
        self.glist.setMaximumHeight(150)
        self.glist.model().rowsMoved.connect(lambda *a: QtCore.QTimer.singleShot(0, self._order_from_list))
        self.glist.itemDoubleClicked.connect(lambda it: self._pick_colour(it.data(QtCore.Qt.UserRole)))
        left.addWidget(self.glist)
        grow = QtWidgets.QHBoxLayout()
        for text, fn in (('▲', lambda: self._move_group(-1)), ('▼', lambda: self._move_group(1)),
                         ('Colour…', lambda: self._pick_colour()), ('Default colours', self._reset_colours)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            if len(text) == 1:
                b.setFixedWidth(36)
            grow.addWidget(b)
        grow.addStretch(1)
        left.addLayout(grow)
        left.addStretch(1)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(380)
        bl.addWidget(lw)
        self.plot = pg.PlotWidget()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.showGrid(y=True, alpha=0.15)
        self.plot.getAxis('left').enableAutoSIPrefix(False)
        bl.addWidget(self.plot, 1)
        split.addWidget(bottom)
        split.setSizes([380, 420])
        lay.addWidget(split, 1)
        self._fill()

    # ---- groups ----------------------------------------------------------------------------
    @staticmethod
    def _g(r):
        return r['group'] or '(no group)'

    def _groups(self):
        """Groups present, in the user's order; new groups go to the end and get the next free colour."""
        present = []
        for r in self.recs:
            if self._g(r) not in present:
                present.append(self._g(r))
        for g in present:
            if g not in self.gorder:
                self.gorder.append(g)
            if g not in self.gcolour:
                used = set(self.gcolour.values())
                free = [c for c in GROUP_COLOURS if c not in used]
                self.gcolour[g] = free[0] if free else pg.intColor(len(self.gcolour), 12).name()
        return [g for g in self.gorder if g in present]

    def _fill_groups(self, groups):
        self.glist.blockSignals(True)
        cur = self.glist.currentItem().data(QtCore.Qt.UserRole) if self.glist.currentItem() else None
        self.glist.clear()
        for g in groups:
            n = sum(self._g(r) == g for r in self.recs)
            it = QtWidgets.QListWidgetItem(_swatch(self.gcolour[g]), f'{g}  (n = {n})')
            it.setData(QtCore.Qt.UserRole, g)
            self.glist.addItem(it)
            if g == cur:
                self.glist.setCurrentItem(it)
        self.glist.blockSignals(False)

    def _order_from_list(self):
        names = [self.glist.item(i).data(QtCore.Qt.UserRole) for i in range(self.glist.count())]
        self.gorder = names + [g for g in self.gorder if g not in names]
        self._fill()

    def _move_group(self, d):
        it = self.glist.currentItem()
        if it is None:
            return
        groups = self._groups()
        g = it.data(QtCore.Qt.UserRole)
        i = groups.index(g)
        j = i + d
        if 0 <= j < len(groups):
            groups[i], groups[j] = groups[j], groups[i]
            self.gorder = groups + [x for x in self.gorder if x not in groups]
            self._fill()

    def _pick_colour(self, g=None):
        if g is None:
            it = self.glist.currentItem()
            if it is None:
                QtWidgets.QMessageBox.information(self, 'Wriggle', 'Click a group in the list first.')
                return
            g = it.data(QtCore.Qt.UserRole)
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.gcolour.get(g, '#0072B2')), self, f'Colour for {g}')
        if c.isValid():
            self.gcolour[g] = c.name()
            self._fill()

    def _reset_colours(self):
        self.gcolour = {}
        self._fill()

    # ---- list management -----------------------------------------------------------------
    def _add(self, fn, name=None, group='', quiet=False):
        try:
            r = load_light(fn)
        except Exception as e:
            if quiet:
                return f'{os.path.basename(fn)}: {e}'
            QtWidgets.QMessageBox.warning(self, 'Wriggle', f'Could not read {os.path.basename(fn)}:\n{e}')
            return
        r['name'], r['group'] = name or r['name'], group
        self.recs = [x for x in self.recs if os.path.abspath(x['path']) != os.path.abspath(fn)] + [r]

    def add_files(self):
        fns, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Add recordings', '', 'Wriggle project (*.npz)')
        for fn in fns:
            self._add(fn)
        self._fill()

    def add_folders(self):
        """Pick several folders at once (Ctrl/Cmd- or Shift-click). Every *_wormtrack.npz inside, also in
        sub-folders, is added; the folder name becomes its group unless the recording already has one."""
        dlg = QtWidgets.QFileDialog(self, 'Add folders (Ctrl/Cmd-click to pick several)')
        dlg.setFileMode(QtWidgets.QFileDialog.Directory)
        dlg.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)   # native dialogs allow only one folder
        dlg.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)
        views = [v for v in dlg.findChildren(QtWidgets.QAbstractItemView) if v.objectName() in ('listView', 'treeView')]
        for v in views:
            v.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        if not dlg.exec():
            return
        dirs = []                       # the dialog only reports one folder: read the selection from its views
        for v in views:
            m = v.model()
            if not hasattr(m, 'filePath') or v.selectionModel() is None:
                continue
            for ix in v.selectionModel().selectedRows(0):
                d = m.filePath(ix)
                if os.path.isdir(d) and d not in dirs:
                    dirs.append(d)
        if not dirs:
            dirs = [d for d in dlg.selectedFiles() if os.path.isdir(d)]
        found = find_projects(dirs)
        old = {os.path.abspath(r['path']): r for r in self.recs}
        errs = []
        prog = QtWidgets.QProgressDialog('Reading recordings…', 'Stop', 0, len(found), self)
        prog.setWindowModality(QtCore.Qt.WindowModal)
        prog.setMinimumDuration(400)
        for k, (fn, grp) in enumerate(found):
            prog.setValue(k)
            QtWidgets.QApplication.processEvents()
            if prog.wasCanceled():
                break
            o = old.get(os.path.abspath(fn))
            e = self._add(fn, o['name'] if o else None, (o['group'] if o and o['group'] else grp), quiet=True)
            if e:
                errs.append(e)
        prog.setValue(len(found))
        self._fill()
        if not found:
            QtWidgets.QMessageBox.information(self, 'Wriggle', 'No Wriggle projects (*_wormtrack.npz) in the chosen folders.')
        elif errs:
            QtWidgets.QMessageBox.warning(self, 'Wriggle', f'{len(found) - len(errs)} of {len(found)} added. Could not read:\n'
                                          + '\n'.join(errs[:15]) + ('\n…' if len(errs) > 15 else ''))

    def add_current(self):
        w = self.win
        if w.tr is None or not w.project_fn:
            return
        w.save_project(quiet=True)
        old = {os.path.abspath(r['path']): r for r in self.recs}.get(os.path.abspath(w.project_fn))
        self._add(w.project_fn, old['name'] if old else None, old['group'] if old else '')
        self._fill()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            if r < len(self.recs):
                self.recs.pop(r)
        self._fill()

    def save_list(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save list', 'comparison.json', 'Comparison (*.json)')
        if fn:
            groups = self._groups()
            json.dump(dict(recordings=[dict(path=r['path'], name=r['name'], group=r['group']) for r in self.recs],
                           groups=[dict(name=g, colour=self.gcolour[g]) for g in groups]),
                      open(fn, 'w', encoding='utf-8'), indent=1)

    def load_list(self, _=None, fn=None):
        if fn is None:
            fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load list', '', 'Comparison (*.json)')
        if not fn:
            return
        missing = []
        D = json.load(open(fn, encoding='utf-8'))
        if isinstance(D, dict):            # lists saved before 0.10.3 are a plain list of recordings
            gs = [g['name'] for g in D.get('groups', [])]
            self.gorder = gs + [g for g in self.gorder if g not in gs]
            self.gcolour.update({g['name']: g['colour'] for g in D.get('groups', []) if g.get('colour')})
            D = D.get('recordings', [])
        for e in D:
            if os.path.exists(e['path']):
                self._add(e['path'], e.get('name'), e.get('group', ''))
            else:
                missing.append(e['path'])
        self._fill()
        if missing:
            QtWidgets.QMessageBox.information(self, 'Wriggle', 'Not found:\n' + '\n'.join(missing))

    # ---- display ---------------------------------------------------------------------------
    def _unit(self):
        us = {r['unit'] for r in self.recs}
        return us.pop() if len(us) == 1 else ('px' if not us else 'mixed')

    def _fill(self):
        self._busy = True
        groups = self._groups()
        self.recs.sort(key=lambda r: groups.index(self._g(r)))     # rows of one group together, in group order
        self._fill_groups(groups)
        u = self._unit()
        self.table.setHorizontalHeaderLabels(['Recording', 'Group'] + [f'{l}\n({unit_of(k, u)})' for _, l, k in KEYS])
        self.table.setRowCount(len(self.recs))
        for r, rec in enumerate(self.recs):
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(rec['name']))
            gi = QtWidgets.QTableWidgetItem(rec['group'])
            gi.setIcon(_swatch(self.gcolour[self._g(rec)]))
            self.table.setItem(r, 1, gi)
            for c, (k, _, _) in enumerate(KEYS):
                it = QtWidgets.QTableWidgetItem(_fmt(rec['vals'][k]))
                it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                it.setToolTip(f"{rec['path']}\nrange {rec['range'][0]:.0f}–{rec['range'][1]:.0f} s, "
                              f"exclusion: {rec['exclusion']}, unit: {rec['unit']}")
                self.table.setItem(r, 2 + c, it)
        self.table.resizeColumnsToContents()
        self._busy = False
        self.replot()

    def _edited(self, it):
        if self._busy or it.row() >= len(self.recs):
            return
        if it.column() == 0:
            self.recs[it.row()]['name'] = it.text()
        elif it.column() == 1:
            self.recs[it.row()]['group'] = it.text().strip()
            QtCore.QTimer.singleShot(0, self._fill)    # re-sort the rows and the group list
            return
        self.replot()

    def replot(self):
        self.plot.clear()
        key = self.cmb.currentData()
        kind = dict((a, c) for a, b, c in KEYS)[key]
        u = self._unit()
        self.plot.setLabel('left', f'{LABEL[key]} ({unit_of(kind, u)})')
        if not self.recs:
            self.stats.setText('No recordings yet.')
            return
        groups = self._groups()
        txt = []
        if u == 'mixed' and kind in ('len', 'speed'):
            txt.append('<b>Some recordings are calibrated in mm and others are not: lengths and speeds are not comparable.</b>')
        rng = np.random.default_rng(0)
        data = []
        for g in groups:
            v = np.array([r['vals'][key] for r in self.recs if self._g(r) == g], float)
            data.append(v[np.isfinite(v)])
        res = GS.compare(data, groups, self.cmb_test.currentData() or 'auto')
        param = res['family'] == 'parametric'
        for gi, g in enumerate(groups):
            v = data[gi]
            x = gi + rng.uniform(-0.12, 0.12, len(v))
            self.plot.plot(x, v, pen=None, symbol='o', symbolSize=9, symbolBrush=pg.mkBrush(self.gcolour[g]),
                           symbolPen=pg.mkPen('k', width=0.5))
            if not len(v):
                continue
            sm = GS._summary(v)
            if param or res['family'] is None and len(v) < 3:
                c, lo, hi = sm['mean'], sm['mean'] - sm['sd'], sm['mean'] + sm['sd']
                desc = f"mean {_fmt(sm['mean'])}" + (f" ± {_fmt(sm['sd'])} (SD)" if len(v) > 1 else '')
            else:
                c, lo, hi = sm['median'], sm['q1'], sm['q3']
                desc = f"median {_fmt(sm['median'])} [{_fmt(sm['q1'])}–{_fmt(sm['q3'])}] (IQR)"
            self.plot.plot([gi - 0.25, gi + 0.25], [c, c], pen=pg.mkPen('k', width=2))
            if hi > lo:
                self.plot.addItem(pg.ErrorBarItem(x=np.array([gi]), y=np.array([c]), top=np.array([hi - c]),
                                                  bottom=np.array([c - lo]), beam=0.15, pen=pg.mkPen('k')))
            txt.append(f'<span style="color:{self.gcolour[g]}">■</span> {g}: n = {len(v)}, {desc}')
        self.plot.getAxis('bottom').setTicks([[(i, g) for i, g in enumerate(groups)]])
        self.plot.setXRange(-0.6, len(groups) - 0.4, padding=0)
        if len(groups) >= 2:
            txt.append(GS.html(res))
        self.stats.setText('<br>'.join(txt))

    def export_stats(self):
        """Every measure: which test was used, the overall p and the post-hoc p values."""
        groups = self._groups()
        if len(groups) < 2:
            QtWidgets.QMessageBox.information(self, 'Statistics', 'Give the recordings at least two group names first.')
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export statistics', 'wormtrack_statistics.csv', 'CSV (*.csv)')
        if not fn:
            return
        u = self._unit()
        mode = self.cmb_test.currentData() or 'auto'
        q = lambda t: '"' + str(t).replace('"', "'") + '"'
        with open(fn, 'w', encoding='utf-8') as fh:
            fh.write(','.join(q(h) for h in ['measure', 'unit', 'choice', 'comparison', 'test', 'statistic', 'p', 'significance']
                              + [f'{g} {c}' for g in groups for c in ('n', 'mean', 'SD', 'median', 'Q1', 'Q3')]
                              + [f'{g} Shapiro-Wilk p' for g in groups]) + '\n')
            for key, label, kind in KEYS:
                data = []
                for g in groups:
                    v = np.array([r['vals'][key] for r in self.recs if self._g(r) == g], float)
                    data.append(v[np.isfinite(v)])
                res = GS.compare(data, groups, mode)
                desc = []
                for sm in res['groups']:
                    desc += [sm[c] if sm else '' for c in ('n', 'mean', 'sd', 'median', 'q1', 'q3')]
                desc += ['' if p is None else p for p in res['normal']]
                for comp, test, stat, p in GS.rows(res):
                    fh.write(','.join([q(label), q(unit_of(kind, u)), q(res['reason']), q(comp), q(test), q(stat),
                                       f'{p:.6g}' if p != '' else '', q(GS.stars(p) if p != '' else '')]
                                      + [f'{v:.6g}' if isinstance(v, float) else str(v) for v in desc]) + '\n')
        self.win.statusBar().showMessage(f'Statistics saved: {fn}', 8000)

    def export_csv(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export table', 'wormtrack_comparison.csv', 'CSV (*.csv)')
        if not fn:
            return
        u = self._unit()
        with open(fn, 'w', encoding='utf-8') as fh:
            fh.write(','.join(['"recording"', '"group"', '"project"', '"range_start_s"', '"range_end_s"', '"exclusion"', '"unit"']
                              + [f'"{l} ({unit_of(k, u)})"' for _, l, k in KEYS]) + '\n')
            for r in self.recs:
                fh.write(','.join([f'"{r["name"]}"', f'"{r["group"]}"', f'"{r["path"]}"', f'{r["range"][0]:.2f}',
                                   f'{r["range"][1]:.2f}', f'"{r["exclusion"]}"', f'"{r["unit"]}"']
                                  + [f'{r["vals"][k]:.6g}' for k, _, _ in KEYS]) + '\n')
