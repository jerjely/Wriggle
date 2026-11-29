"""Tracking engine: background, segmentation, initialisation and frame-to-frame fitting.

Coordinates stored in Tracker.CL are full-resolution pixels; index 0 is always
the head, index -1 the tail.
"""
import time
import cv2
import numpy as np
from collections import deque
from scipy import ndimage as ndi
from scipy.ndimage import uniform_filter1d

from .wormseg import (make_background, dish_roi, find_wall, _wall_radius, static_thin, segment, skeleton_graph_info, SCALE,
                      absorbance)
from .pattern import Pattern
from .wormmodel import WormModel, longest_trail, resample, reroute, tip_kinds, path_length


def measure_activity(job, progress=None, stop_flag=lambda: False, step=2):
    """Returns (activity, outline centre) for every tracked frame, straight from the body
    outline. Activity: the share
    of the outline that was not body one second earlier (0 = did not move, 1 = moved away
    completely). Needs no fitted line. Every `step`-th frame is read; the rest is filled in.
    Opens the video by itself, so it can run while the window shows other frames."""
    cap = cv2.VideoCapture(job['path'])
    nfr, fps = job['nfr'], job['fps']
    lag = max(1, int(round(fps / step)))                   # in read frames
    out = np.full(nfr, np.nan, np.float32)
    mc = np.full((nfr, 2), np.nan, np.float32)
    idx = np.flatnonzero(job['tracked'])
    if len(idx) == 0:
        return out, mc
    a, b = int(idx[0]), int(idx[-1]) + 1
    hist = deque(maxlen=lag + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    for i in range(a, b):
        if stop_flag():
            break
        if (i - a) % step:
            cap.grab()
            continue
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(f, job['size'], interpolation=cv2.INTER_AREA)[..., 1]
        cl = job.get('CL')
        m = segment(g, job['bg'], job['roi'], job['thr'], wall_zone=job['wall_zone'], static=job['static'],
                    near=None if cl is None else cl[i].astype(float) / SCALE)[0]
        hist.append(m)
        if m.any():
            ys, xs = np.nonzero(m)
            mc[i] = (xs.mean() * SCALE, ys.mean() * SCALE)
        if len(hist) == lag + 1 and m.any():
            out[i] = (m & ~hist[0]).sum() / m.sum()
        if progress and (i - a) % (50 * step) == 0:
            progress(i - a, b - a)
    cap.release()
    ok = np.isfinite(out)
    if ok.sum() >= 2:                                      # fill the frames in between
        k = np.arange(a, b)
        fill = np.interp(k, np.flatnonzero(ok), out[ok], left=np.nan, right=np.nan)
        first = int(np.flatnonzero(ok)[0])
        fill[:first - a] = np.nan
        out[a:b] = fill
    okc = np.isfinite(mc[:, 0])
    if okc.sum() >= 2:
        k = np.arange(a, b)
        for j in (0, 1):
            mc[a:b, j] = np.interp(k, np.flatnonzero(okc), mc[okc, j])
    out[~job['tracked']] = np.nan
    mc[~job['tracked']] = np.nan
    return out, mc


def end_state(mask, X, r, R):
    """Is the end X[0] a free tip of the silhouette?
    Returns (U, C): U = body area near the terminal 10 % that no part of the model
    explains (units of R^2); C = fraction of the sector ahead of the tip (+-60 deg,
    1-2.5 R) that is body. A free tip has background ahead (C ~ 0) and no unexplained
    body next to it (U small)."""
    n = len(X)
    k = int(round(0.10 * (n - 1)))
    c = X[:k + 1]
    x0, y0 = np.floor(c.min(0) - 3 * R).astype(int)
    x1, y1 = np.ceil(c.max(0) + 3 * R).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    yy, xx = np.nonzero(mask[y0:y1, x0:x1])
    if len(xx) == 0:
        return np.nan, np.nan
    P = np.c_[xx + x0, yy + y0].astype(float)
    near = np.sqrt(((P[:, None] - c[None]) ** 2).sum(-1)).min(1) < 2.0 * R
    rr = np.maximum(r, 0.8 * R)
    dA = (np.sqrt(((P[near][:, None] - X[None]) ** 2).sum(-1)) - rr[None]).min(1)
    U = float((dA > 2.5).sum()) / R ** 2
    t = X[0] - X[2]
    t = t / (np.linalg.norm(t) + 1e-9)
    v = P - X[0]
    d = np.linalg.norm(v, axis=1) + 1e-9
    cone = (d > 1.0 * R) & (d < 2.5 * R) & ((v @ t) / d > 0.5)
    C = cone.sum() / (np.pi * (2.5 ** 2 - 1) * R ** 2 / 3)
    return U, float(C)


class Tracker:
    def __init__(self, path, npts=50, thr=0.25):
        self.path, self.npts, self.thr = path, npts, thr
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f'cannot open {path}')
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.nfr = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (self.W // SCALE, self.H // SCALE)
        self.bg = self.roi = self.circle = None
        self.wall = None              # inner wall radius / rim radius (None: search area ends at 88 %)
        self.wall_zone = None
        self.static = None            # thin dark things that never move (wall line, scratches)
        self.static0 = None           # ... as found without knowing where the worm is
        self.wmax0 = None             # widest half-width of the body where the head was set
        self.R = self.L0 = None
        self.rprof = None             # measured half-width along the body, head to tail (learn_profile)
        self.anchors = {}             # frame -> body drawn by hand (working px), see set_anchors
        self.anchors_skipped = []     # drawn bodies not used because they are far too short
        self._turned = set()          # frames where a drawn body turned head and tail round
        self.model = None
        self.CL = np.full((self.nfr, npts, 2), np.nan, np.float32)
        self.Q = np.full((self.nfr, 2), np.nan, np.float32)
        self.PM = np.full(self.nfr, np.nan, np.float32)   # pattern margin (>0 = labels ok)
        self.ES = np.full((self.nfr, 4), np.nan, np.float32)  # head U, C, tail U, C
        self.NC = np.full((self.nfr, 2), np.nan, np.float32)  # network tip confidence at head, tail
        self.MC = np.full((self.nfr, 2), np.nan, np.float32)  # centre of the body outline (full-res px)
        self.AC = np.full(self.nfr, np.nan, np.float32)       # activity: share of the body outline that
                                                              # was not body one second earlier
        self.nh = None                                    # optional WormNet helper
        self._bgnet = None
        self.pat = None
        self.events = []                                  # automatic head/tail corrections
        self._pos = -1

    # ---- video access ------------------------------------------------------------------
    def read(self, i):
        if i != self._pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.cap.read()
        if not ok:
            self._pos = -1
            return None, None
        self._pos = i
        s = cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)
        if self.nh is not None:                   # frame at the network's resolution
            ns = self.nh.scale
            self._gnet = cv2.resize(f, (self.W // ns, self.H // ns),
                                    interpolation=cv2.INTER_AREA)[..., 1]
        return s, s[..., 1]

    # ---- setup -------------------------------------------------------------------------
    def build_background(self, nsamp=120, progress=None):
        idx = np.linspace(0, self.nfr - 1, nsamp).astype(int)
        samp = []
        for k, i in enumerate(idx):
            _, g = self.read(i)
            if g is not None:
                samp.append(g)
            if progress:
                progress(k + 1, len(idx))
        samp = np.array(samp)
        self.bg = make_background(samp)
        self.roi, self.circle = dish_roi(self.bg)
        # (wall_background() was tried here and made things worse: a worm on the dark wall
        #  has too little contrast against a background that keeps the wall)
        self.wall = find_wall(samp, self.bg, self.circle)
        self.wall_zone = None
        if self.wall is not None:
            self.roi, self.circle, self.wall_zone = dish_roi(self.bg, self.wall)
        # Marks on the wall line itself (dashes, drops) that a worm's end would stick to. Only
        # within a few pixels of that line: taken over the whole dish, this also removed a
        # part of the worm that stays in one place and is faint (100-as_48h_06, head third).
        self.static = None
        if self.wall is not None:
            cx, cy, r = [float(v) for v in self.circle]
            yy, xx = np.mgrid[:self.bg.shape[0], :self.bg.shape[1]]
            rr = np.hypot(xx - cx, yy - cy)
            rw = _wall_radius(self.wall, np.arctan2(yy - cy, xx - cx)) * r
            self.static = np.where(np.abs(rr - rw) <= 5, static_thin(samp, self.bg), 0).astype(np.float32)
        self.static0 = None if self.static is None else self.static.copy()

    def clean_static(self, worm_mask, nsamp=40):
        """Once it is known where the worm is (the head click): everything else in the dish that
        is dark all through the video - a thick wall ring, dirt, drops - is not the worm, and is
        taken off from now on. Whatever touches the worm in this frame is left alone (it may be
        the worm itself, lying still for the whole video)."""
        if self.bg is None or self.wall is None:
            return
        from .wormseg import absorbance
        pos = self._pos
        A = []
        for i in np.linspace(0, self.nfr - 1, nsamp).astype(int):
            _, g = self.read(int(i))
            if g is not None:
                A.append(absorbance(cv2.GaussianBlur(g, (3, 3), 0), self.bg))
        self._pos = -2                           # the next read() seeks
        if len(A) < 10:
            return
        S = np.percentile(np.array(A), 20, axis=0).astype(np.float32)     # there in 80 % of frames
        lab, n = ndi.label(S > 0.4 * self.thr)
        own = np.unique(lab[ndi.binary_dilation(worm_mask, iterations=10)])
        add = np.where((lab > 0) & ~np.isin(lab, own), S, 0).astype(np.float32)
        add = ndi.grey_dilation(add, size=(3, 3))                        # and its soft edge
        base = self.static0 if self.static0 is not None else np.zeros_like(add)
        self.static = np.maximum(base, add)

    def mask(self, gray, near=None):
        """near: where the worm is (working-resolution points), see segment()."""
        return segment(gray, self.bg, self.roi, self.thr, wall_zone=self.wall_zone, static=self.static,
                       near=near)[0]

    def _ensure_model(self):
        if self.model is None and self.R is not None:
            self.model = WormModel(n=self.npts, R=self.R, L0=self.L0)
            self.model.set_profile(self.rprof)
        if self.pat is None and self.R is not None:
            self.pat = Pattern(self.R)

    def set_anchors(self, frames, pts):
        """Bodies drawn by hand (the training labels: frames, and one (k, 2) array of full-
        resolution points per frame, head first). When tracking reaches such a frame the line
        is laid along the drawn body: a track that has lost the body gets it back there, and
        the head is where the user drew it.
        A drawn body much shorter than the others (under 0.7 x their median length, with at
        least 5 drawn) is left out: it was most likely drawn only in part, and the line must
        not be forced onto it. self.anchors_skipped lists those frames."""
        self.anchors, self.anchors_skipped = {}, []
        cand = {}
        for f, p in zip(np.asarray(frames, int), pts):
            p = np.asarray(p, float)
            p = p[np.isfinite(p).all(1)] if p.ndim == 2 else p
            if len(p) >= 5 and 0 <= int(f) < self.nfr:
                cand[int(f)] = (resample(p / SCALE, self.npts), path_length(p / SCALE))
        if not cand:
            return
        med = float(np.median([L for _, L in cand.values()]))
        for f, (X, L) in cand.items():
            if len(cand) >= 5 and L < 0.7 * med:
                self.anchors_skipped.append(f)
            else:
                self.anchors[f] = X
        self.anchors_skipped.sort()

    def _two_bodies(self):
        """Half-width of the outline beyond which it must be more than one body thick."""
        if self.model is not None and self.model.rprof is not None:
            return 1.6 * max(self.R, float(self.model.rprof.max()))
        return 1.6 * self.R

    def _max_length(self):
        """A line longer than this (working px) is not this body: in the hand-drawn bodies
        of two videos the longest was 1.32 x the length at the start."""
        L = max(self.L0 or 0.0, self.model.L0 or 0.0)
        return 1.45 * L if L > 0 else None

    def learn_profile(self, extra=None, progress=None):
        """Measure how wide the body is along its length (head to tail) on the bodies drawn
        by hand: at least 8 of them in which the body does not touch itself. Used only when
        the body is clearly uneven (thickest part more than 1.5 x the usual half-width): then
        the line gets that width profile instead of one width (see WormModel.set_profile).
        Without enough drawn bodies nothing changes. Returns True if a profile is now in use."""
        self._ensure_model()
        if self.model is None:
            return False
        lines = []
        if extra is not None and 'lab_frames' in extra:
            for f, p in zip(np.asarray(extra['lab_frames'], int), extra['lab_pts']):
                p = np.asarray(p, float)
                p = p[np.isfinite(p[:, 0])]
                if len(p) < 5 or not 0 <= int(f) < self.nfr:
                    continue
                X = resample(p / SCALE, self.npts)
                D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
                far = np.abs(np.subtract.outer(np.arange(self.npts), np.arange(self.npts))) >= 6
                if D[far].min() >= 4.0 * self.R:          # lies open: no part beside another
                    lines.append((int(f), X))
        prof = []
        for j, (f, X) in enumerate(sorted(lines, key=lambda t: t[0])):
            _, g = self.read(f)
            if g is None:
                continue
            m = self.mask(g, X)
            if not m.any():
                continue
            dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            prof.append(ndi.map_coordinates(dt, [X[:, 1], X[:, 0]], order=1, mode='nearest'))
            if progress:
                progress(j + 1, len(lines))
        self._pos = -2
        if len(prof) < 8:
            return self.rprof is not None
        r = uniform_filter1d(np.median(np.array(prof), axis=0), 5, mode='nearest')
        if r.max() <= 1.5 * self.R:
            self.rprof = None                  # an even body: one width, as always
        else:
            self.rprof = np.maximum(r, 0.35 * self.R)
        self.model.set_profile(self.rprof)
        return self.rprof is not None

    def _end_states(self, m, X):
        return (*end_state(m, X, self.model.r, self.R),
                *end_state(m, X[::-1], self.model.r, self.R))

    def compute_end_states(self, stop_flag=lambda: False, progress=None):
        """Fill ES for tracked frames that lack it (projects from older versions)."""
        self._ensure_model()
        todo = np.flatnonzero(np.isfinite(self.CL[:, 0, 0]) & ~np.isfinite(self.ES[:, 1]))
        for j, i in enumerate(todo):
            if stop_flag():
                break
            _, g = self.read(int(i))
            if g is None:
                continue
            X = self.CL[i].astype(float) / SCALE
            self.ES[i] = self._end_states(self.mask(g, X), X)
            if progress and j % 50 == 0:
                progress(j, len(todo))

    def load_network(self, weights):
        from .nethelper import NetHelper
        self.nh = NetHelper(weights)
        self._bgnet = None
        self._pos = -2

    def _net(self, m):
        if self.nh is None:
            return None
        if self._bgnet is None:
            ns = self.nh.scale
            self._bgnet = cv2.resize(self.bg, (self.W // ns, self.H // ns),
                                     interpolation=cv2.INTER_LINEAR)
        return self.nh.infer(self._gnet, self._bgnet, m, SCALE)

    def _net_conf(self, net, X):
        """Network confidence that a (compatible) tip sits at the head / tail end, and the
        network's vote on the labels: +1 agrees, -1 says they are swapped, 0 no opinion."""
        out, vote = [0.0, 0.0], 0
        if net is None:
            return (np.nan, np.nan), 0
        t = net['tips']
        if len(t) == 0:
            return out, 0
        kinds = tip_kinds(t)
        for j, e in enumerate((X[0], X[-1])):
            want = 1 if j == 0 else -1
            near = np.linalg.norm(t[:, :2] - e, axis=1) < 1.2 * self.R
            ok = near & (kinds != -want)
            if ok.any():
                out[j] = float(t[ok, 2].max())
            vote += int(np.sum(kinds[near] == want)) - int(np.sum(kinds[near] == -want))
        return out, int(np.sign(vote))

    def _absorb(self, gray):
        return cv2.blur(absorbance(gray, self.bg), (5, 5))

    def init_at(self, i, head_xy_full=None):
        """Initialise the centreline at frame i from the skeleton. The end nearest
        head_xy_full (full-res px) becomes the head. Works best when both ends are
        visible in that frame."""
        _, g = self.read(i)
        if g is None:
            raise RuntimeError(f'cannot read frame {i}')
        m = self.mask(g, None if head_xy_full is None else np.asarray(head_xy_full, float) / SCALE)
        if m.sum() == 0:
            raise RuntimeError('no worm found in this frame (check the threshold)')
        if head_xy_full is not None and self.wall is not None:
            self.clean_static(m)
            _, g = self.read(i)
            m = self.mask(g, np.asarray(head_xy_full, float) / SCALE)
        sk, _, _, _ = skeleton_graph_info(m)
        path = longest_trail(sk)
        if path is None or len(path) < 10:
            raise RuntimeError('could not trace the body in this frame; try another frame')
        path = uniform_filter1d(path, 5, axis=0, mode='nearest')
        if self.R is None:
            dt = ndi.distance_transform_edt(m)
            self.R = float(np.median(dt[sk]))
            self.wmax0 = float(dt.max())
            self.L0 = 1.03 * float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        self._ensure_model()
        self.model.set_net(None)
        X, q = self.model.fit(m, resample(path, self.npts), None, maxiter=400)
        X, q = self._refine(m, X, q)
        if head_xy_full is not None:
            h = np.asarray(head_xy_full, float) / SCALE
            if np.linalg.norm(X[-1] - h) < np.linalg.norm(X[0] - h):
                X = X[::-1].copy()
        self.CL[i] = X * SCALE
        self.Q[i] = q
        self.ES[i] = self._end_states(m, X)
        z = self.pat.profile(self._absorb(g), X)
        if head_xy_full is not None and self.pat.ref is not None and self.pat.margin(z) < 0:
            self.pat.reset()            # the user's click overrules the stored pattern
        mg = self.pat.margin(z)
        self.PM[i] = mg
        self.pat.update(z, mg if np.isfinite(mg) else 1.0)
        return X, q

    def size_from_lines(self, lines):
        """Body half-width and length (working px) measured on bodies drawn by hand: lines is a
        list of (frame, X), X a line from head to tail in working px. The length is the drawn
        length (median over the frames). The half-width is measured where the body lies free,
        with nothing beside it: there the outline's half-width along the line is the body's.
        In a tight coil the gaps between the turns fill in and the outline is one blob, so
        where the body lies beside another part of itself only half the distance to that part
        is trusted. Returns (R, L, wmax) or None."""
        free, local, Ls = [], [], []
        for f, X in lines:
            if path_length(X) < 10:
                continue
            _, g = self.read(int(f))
            if g is None:
                continue
            X = resample(X, int(np.clip(path_length(X), 50, 600)))    # a point every ~1 px
            m = self.mask(g, X)
            if not m.any():
                continue
            dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            d = ndi.map_coordinates(dt, [X[:, 1], X[:, 0]], order=1, mode='nearest')
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
            D[np.abs(arc[:, None] - arc[None]) < np.maximum(4 * d[:, None], 12)] = np.inf
            c = D.min(1)                          # distance to the nearest other part of the body
            keep = (arc > 8) & (arc < arc[-1] - 8)   # not the tapering tips
            keep &= d >= 1.0                         # only where the line lies on the outline
            if keep.sum() < 10:                      # (a line drawn where the outline is missing,
                continue                             #  e.g. in the wall ring, tells nothing)
            d, c = d[keep], c[keep]
            fr = c > 2.5 * d
            free.append(d[fr])
            local.append(float(np.median(np.minimum(d, 0.5 * c))))
            Ls.append(path_length(X))
        self._pos = -2
        if not Ls:
            return None
        free = np.concatenate(free) if free else np.zeros(0)
        self.size_rough = len(free) < 15          # no free body anywhere: the width is only rough
        if len(free) >= 15:                       # at least ~15 px of body lying free
            R = float(np.median(free))
            W = float(np.clip(np.percentile(free, 95), 1.6 * R, 2.7 * R))
        else:                                     # coiled in every drawn frame
            R = float(np.median(local))
            W = 2.0 * R
        if not R >= 1.0:
            return None
        return R, float(np.median(Ls)), W

    def apply_size(self, lines):
        """Takes the body's width and length from the bodies drawn by hand when none is known
        yet, or when the stored ones are far from them (length off by more than a third, width
        by more than half: they were then measured on a coiled frame). Projects whose stored size
        agrees with the drawings keep it, so they track exactly as before. Returns a note, or ''."""
        lines = list(lines)
        if len(lines) > 30:                       # enough for a median, and quick
            lines = [lines[0]] + lines[1::max(1, (len(lines) - 1) // 29)]
        self.size_applied = False
        est = self.size_from_lines(lines)
        if est is None:
            return ''
        R, L, W = est
        if self.R and self.L0:
            if 0.75 <= L / self.L0 <= 1.33 and 0.67 <= R / self.R <= 1.5:
                return ''
            note = (f'body size taken from your drawn bodies: half-width {self.R:.1f} -> {R:.1f} px, '
                    f'length {self.L0:.0f} -> {L:.0f} px (working resolution)')
        else:
            note = ''
        self.R, self.L0, self.wmax0 = R, L, W
        self.size_applied = True
        self.rprof = None
        self.model = None
        self.pat = None
        self._ensure_model()
        return note

    def init_from_line(self, i, pts_full):
        """Starts the track at frame i from a body drawn by hand (full-resolution points, head
        first). The drawn line is the fit at this frame; the body's width and length come from
        it (and from the other drawn bodies) unless they are already known and agree.
        Returns a note about the body size, or ''."""
        p = np.asarray(pts_full, float)
        p = p[np.isfinite(p).all(1)]
        if len(p) < 4:
            raise RuntimeError('draw the body with at least 4 points, head first')
        X = resample(p / SCALE, self.npts)
        _, g = self.read(i)
        if g is None:
            raise RuntimeError(f'cannot read frame {i}')
        m = self.mask(g, X)
        if m.sum() == 0:
            raise RuntimeError('no worm found under the drawn line (check the threshold)')
        cleaned = (self.static is not None and self.static0 is not None
                   and not np.array_equal(self.static, self.static0))
        if self.wall is not None and not cleaned:
            # the first start only: once the dark things that are not the worm are known, they
            # stay (worked out again on a frame where the worm lies in the wall ring, the ring
            # would count as worm)
            self.clean_static(m)
            _, g = self.read(i)
            m = self.mask(g, X)
        lines = [(i, X)] + [(f, Y) for f, Y in self.anchors.items() if f != i]
        note = self.apply_size(lines)
        if self.size_applied and getattr(self, 'size_rough', False):
            note = '; '.join(x for x in (note, 'the worm is coiled in every drawn frame, so its width is only roughly '
                                         'known: also draw the body on a frame where part of it lies free (the head '
                                         'or tail sticking out is enough), then track') if x)
        self._ensure_model()
        self.model.set_net(None)
        self.model.prepare(m)
        q = self.model.quality(X)
        self.CL[i] = X * SCALE
        self.Q[i] = q
        self.ES[i] = self._end_states(m, X)
        z = self.pat.profile(self._absorb(g), X)
        if self.pat.ref is not None and self.pat.margin(z) < 0:
            self.pat.reset()            # the drawing overrules the stored pattern
        mg = self.pat.margin(z)
        self.PM[i] = mg
        self.pat.update(z, mg if np.isfinite(mg) else 1.0)
        return note

    # ---- tracking ----------------------------------------------------------------------
    def _unfold(self, m, X, q):
        """When the whole body lies open as one plain line (no loop, at most short side spurs,
        nowhere wider than a single body), the fitted line must run along it exactly once. If it is clearly
        longer than the body, the spare length has been tucked away as a fold or loop (this
        happens when the worm shortens): the line is then laid along the outline's middle
        afresh, keeping which end is the head. Only for projects started with this version
        (they store the body's width), so that older projects track exactly as before."""
        if self.wmax0 is None:
            return X, q
        dt = ndi.distance_transform_edt(m)
        if dt.max() > 1.2 * self.wmax0:
            return X, q
        sk, ends, branches, holes = skeleton_graph_info(m)
        if holes or len(ends) < 2:
            return X, q
        Lf = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
        if Lf <= 1.08 * (1.15 * sk.sum() + 1.5 * self.R):
            return X, q                       # cheap test first: no spare length to speak of
        path = longest_trail(sk)
        if path is None or len(path) < 10 or len(path) < 0.9 * sk.sum():
            return X, q                       # more than short side spurs: not a plain line
        Ls = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) + 1.5 * self.R
        if Lf <= 1.08 * Ls:
            return X, q
        Xs = resample(path, self.model.n)
        if (np.linalg.norm(Xs[0] - X[-1]) + np.linalg.norm(Xs[-1] - X[0])
                < np.linalg.norm(Xs[0] - X[0]) + np.linalg.norm(Xs[-1] - X[-1])):
            Xs = Xs[::-1].copy()
        L_keep = self.model.L0
        self.model.L0 = Ls
        try:
            X2, q2 = self.model.fit(m, Xs, None, maxiter=80, use_tips=False)
        finally:
            self.model.L0 = L_keep
        if q2[0] >= q[0] - 0.02:
            self.model.L0 = 0.9 * L_keep + 0.1 * Ls        # the body really is shorter now
            return X2, q2
        return X, q

    def _shorten(self, m, X, q):
        """A line much longer than the body can be has been led astray (along the dish wall,
        or doubled back on itself to fill an outline that is wider than the body there). If
        the outline's own middle line is a plausible body, the line is laid along that afresh,
        keeping which end is the head."""
        Lmax = self._max_length()
        Lf = path_length(X)
        if Lmax is None or Lf <= Lmax:
            return X, q
        sk = skeleton_graph_info(m)[0]
        path = longest_trail(sk)
        if path is None or len(path) < 10:
            return X, q
        path = uniform_filter1d(path, 5, axis=0, mode='nearest')
        Ls = path_length(path) + 1.5 * self.R
        if not 0.7 * Lmax / 1.45 <= Ls <= Lmax:
            return X, q
        Xs = resample(path, self.model.n)
        if (np.linalg.norm(Xs[0] - X[-1]) + np.linalg.norm(Xs[-1] - X[0])
                < np.linalg.norm(Xs[0] - X[0]) + np.linalg.norm(Xs[-1] - X[-1])):
            Xs = Xs[::-1].copy()
        X2, q2 = self.model.fit(m, Xs, None, maxiter=80, use_tips=False)
        if path_length(X2) <= Lmax and q2[0] >= q[0] - 0.08:
            return X2, q2
        return X, q

    def _refine(self, m, X, q):
        """With a network loaded: lay the line along the network's trace where that is clearly
        better (a coiled worm, see _follow_net). Used for a frame that is fitted on its own."""
        if self.nh is None:
            return X, q
        net = self._net(m)
        if net is None:
            return X, q
        self.model.set_net(net)
        ys, xs = np.nonzero(m)
        self.model.coiled = bool(
            float(np.hypot(np.ptp(xs), np.ptp(ys))) < 0.7 * 1.1 * len(net['pts'])
            or cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max() > self._two_bodies())
        L_keep = self.model.L0
        X2, q2 = self._follow_net(m, net, X, q)
        if X2 is X:
            self.model.L0 = L_keep
        self.model.set_net(None)
        self.model.coiled = False
        return X2, q2

    def refine_frame(self, i):
        """Re-lay the stored line of frame i along the network's trace if that is clearly better
        (the first frame of a track is fitted before the network can help)."""
        X = self.CL[i]
        if self.nh is None or not np.isfinite(X).all():
            return
        self._ensure_model()
        _, g = self.read(i)
        X = X.astype(float) / SCALE
        m = self.mask(g, X)
        if not m.any():
            return
        self.model.prepare(m)
        q = self.model.quality(X)
        X2, q2 = self._refine(m, X, q)
        if X2 is not X:
            if np.linalg.norm(X2[0] - X[0]) > np.linalg.norm(X2[-1] - X[0]):
                X2 = X2[::-1].copy()                   # keep head and tail as they were
            self.CL[i] = X2 * SCALE
            self.Q[i] = q2

    def smooth(self, a=0, b=None, win=7):
        """Steady the line over time. From frame to frame the fit trembles a little, and now and
        then it jumps somewhere for a frame or two and back - a worm does neither within a
        quarter of a second. Each point of the line takes the median of its positions over
        `win` frames (which removes jumps shorter than half of that), followed by a light
        average. Slower, real movement is kept."""
        b = self.nfr if b is None else min(b, self.nfr)
        a = max(a - win, 0)
        b = min(b + win, self.nfr)
        ok = np.isfinite(self.CL[a:b, 0, 0])
        if ok.sum() < win:
            return
        cut = ok.astype(int)
        cuts = [f - a for f in self._turned if a < f < b]           # head and tail turned round
        edges = np.flatnonzero(np.diff(np.r_[0, cut, 0]))           # there: two stretches
        pairs = []
        for s0, s1 in zip(edges[::2], edges[1::2]):
            inner = sorted(c for c in cuts if s0 < c < s1)
            pairs += list(zip([s0] + inner, inner + [s1]))
        for s0, s1 in pairs:                                        # each unbroken stretch
            if s1 - s0 < win:
                continue
            C = self.CL[a + s0:a + s1].astype(np.float64)
            C = ndi.median_filter(C, size=(win, 1, 1), mode='nearest')
            C = ndi.convolve1d(C, np.array([0.25, 0.5, 0.25]), axis=0, mode='nearest')
            self.CL[a + s0:a + s1] = C

    def _explained(self, net, X):
        """Share of the network's body trace that the fitted line runs along."""
        if net is None:
            return 1.0
        ys, xs = np.nonzero(net['mid'] > 0.5)
        if len(xs) < 30:
            return 1.0
        Z = np.repeat(X, 2, axis=0)[:-1].copy()        # the line, twice as densely
        Z[1::2] = 0.5 * (X[:-1] + X[1:])
        d2 = ((xs[:, None] - Z[None, :, 0]) ** 2 + (ys[:, None] - Z[None, :, 1]) ** 2).min(1)
        return float((d2 <= (0.6 * self.R) ** 2).mean())

    def _drop_static_tips(self, net):
        """Something dark and fixed in the dish (a bar or speck in the wall ring) can look like a
        worm's tip to the network. Once the worm touches it, the line's end gets pulled onto it
        and stays there, folded back from the real end. Such a tip does not move: a tip lying on
        dark ground that is there all through the video (the static map) and has been found at
        the same place (within 2 px) in at least 80 % of the last 15-30 frames is left out.
        A real tip that lies still that long on such ground loses only the network's pull."""
        if net is None:
            return net
        tips = net['tips']
        hist = getattr(self, '_tip_hist', None)
        if hist is None:
            return net
        hist.append(tips[:, :2].copy() if len(tips) else np.zeros((0, 2)))
        if len(hist) < 15 or not len(tips):
            return net
        st = self.static if self.static is not None else self.static0
        if st is None:
            return net
        keep = np.ones(len(tips), bool)
        for k, t in enumerate(tips):
            xi = int(np.clip(round(t[0]), 0, st.shape[1] - 1))
            yi = int(np.clip(round(t[1]), 0, st.shape[0] - 1))
            if st[yi, xi] <= 0.4 * self.thr:
                continue
            seen = sum(1 for h in list(hist)[:-1] if len(h) and np.min(np.linalg.norm(h - t[:2], axis=1)) <= 2.0)
            if seen >= 0.8 * (len(hist) - 1):
                keep[k] = False
        if keep.all():
            return net
        net = dict(net)
        net['tips'] = tips[keep]
        return net

    def _follow_net(self, m, net, X, q):
        """A coiled worm: the outline is one blob and says little about how the body runs in
        it, but the network draws the body through the coil. When the fitted line leaves a
        good part of that trace unexplained (it takes a short cut through the coil), the trace
        is followed from the head tip to the tail tip, through the crossings, and the line is
        laid along that route; its length becomes the line's length."""
        if not self.model.coiled:                      # a worm lying free is the fit's business
            return X, q
        ex = self._explained(net, X)
        Lf = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
        Lt = 1.1 * len(net['pts'])                     # about the length of the network's trace
        if ex >= 0.82 and 0.85 * Lt <= Lf <= 1.2 * Lt:
            return X, q                                # (a line much longer than the trace zigzags across the coil)
        tips = net['tips']
        from .nethelper import trace_midline
        # Where the trace starts: at each end of the line, the network's tip next to it (head
        # or tail - in a tight spiral the inner end is often taken for a head), or the line's
        # end itself if it lies on the trace. From there the trace is followed until the body
        # runs out: no tip is needed at the other end, which in a spiral is often hidden in
        # the middle. The route that accounts for most of the trace wins; of equally good ones
        # the shortest.
        Lmax = self._max_length()
        ref = getattr(self, '_route_len', None)
        if ref is None:
            ref = self._route_len = deque(maxlen=40)
        mid = net['mid']
        starts = []
        for e in (X[0], X[-1]):
            s0 = None
            if len(tips):
                dd = np.linalg.norm(tips[:, :2] - e, axis=1)
                k = int(np.argmin(dd))
                if dd[k] <= 6.0 * self.R:
                    s0 = tips[k, :2]
            if s0 is None:
                xi = int(np.clip(round(e[0]), 0, mid.shape[1] - 1)); yi = int(np.clip(round(e[1]), 0, mid.shape[0] - 1))
                if mid[yi, xi] > 0.3:
                    s0 = np.asarray(e, float)
            if s0 is not None and not any(np.linalg.norm(s0 - z) < 2 * self.R for z in starts):
                starts.append(np.asarray(s0, float))
        cands = []
        for s0 in starts:
            r_, cov = trace_midline(mid, s0, None, 1.5 * self.R, Lexp=self.L0)
            if r_ is not None and cov >= 0.9:
                Lr_ = path_length(r_)
                if Lmax is None or Lr_ <= Lmax:
                    cands.append((cov, Lr_, r_))
        if not cands:
            return X, q
        top = max(c[0] for c in cands)
        _, Lr, route = min((c for c in cands if c[0] >= top - 0.03), key=lambda c: abs(c[1] - self.L0))
        if len(ref) >= 5 and not 0.75 * np.median(ref) <= Lr <= 1.3 * np.median(ref):
            return X, q                                # not the length this body has had so far
        ref.append(Lr)
        Xs = resample(route, self.model.n)
        # which end is the head: the route end that lies closest to an end of the line keeps
        # that end's name. (Comparing both ends together fails when the line's other end has
        # wandered into the coil: it may then lie nearer the wrong end of the route.)
        dd = np.array([[np.linalg.norm(Xs[a] - X[b]) for b in (0, -1)] for a in (0, -1)])
        a_, b_ = np.unravel_index(np.argmin(dd), dd.shape)
        if a_ != b_:
            Xs = Xs[::-1].copy()
        L_keep = self.model.L0
        self.model.L0 = Lr if Lmax is None else min(Lr, Lmax / 1.45 * 1.33)   # never longer than a body can stretch
        # the route itself is the line: a fit would only round its tight turns off again
        X2, e2 = Xs, self._explained(net, Xs)
        self.model.prepare(m)
        q2 = self.model.quality(X2)
        if e2 > ex + 0.05 or (e2 >= ex - 0.02 and (Lr > 1.1 * Lf or Lf > 1.2 * Lt >= 0.9 * Lr)):
            return X2, q2
        self.model.L0 = L_keep
        return X, q

    def track(self, start, stop, stop_flag=lambda: False, progress=None, every=5):
        """Track frames start+1 .. stop-1 (see _track), then steady the line over time."""
        self.refine_frame(start)
        r = self._track(start, stop, stop_flag, progress, every)
        last = int(r) if r is not None else stop
        self.smooth(start, last)
        return r

    def _track(self, start, stop, stop_flag=lambda: False, progress=None, every=5):
        """Track frames start+1 .. stop-1, starting from the fit stored at `start`.
        The darkness pattern along the body judges head/tail: it chooses between
        alternative fits and relabels a stretch whose labels contradict it.
        Returns the last frame processed + 1."""
        self._ensure_model()
        pat = self.pat
        Xprev = Xpp = self.CL[start].astype(float) / SCALE
        recent_s = deque(maxlen=15)       # recent pattern scores
        rr_wait = rr_fail = 0
        self._tip_hist = deque(maxlen=30)   # the network's tips in the last frames (_drop_static_tips)
        last_fix = -10 ** 9
        recent_m = deque(maxlen=90)       # recent (frame, margin)
        recent_v = deque(maxlen=60)       # recent (frame, network vote on the labels)
        t0 = time.time()
        alag = max(1, int(round(self.fps)))                # activity looks one second back
        ahist = deque(maxlen=alag + 1)
        for i in range(start + 1, stop):
            if stop_flag():
                return i
            s, g = self.read(i)
            if g is None:
                return i
            anchor = self.anchors.get(i) if self.anchors else None
            m = self.mask(g, Xprev if anchor is None else anchor)
            ahist.append((i, m))
            if m.any():
                ys_, xs_ = np.nonzero(m)
                self.MC[i] = (xs_.mean() * SCALE, ys_.mean() * SCALE)
            if ahist[0][0] == i - alag and m.any():
                self.AC[i] = (m & ~ahist[0][1]).sum() / m.sum()
            if m.sum() == 0:
                self.Q[i] = 0
                continue
            A = self._absorb(g)
            net = self._drop_static_tips(self._net(m))
            self.model.set_net(net)
            # coiled or folded: the outline is clearly shorter than the body the network traces
            # in it, or somewhere clearly wider than one body
            self.model.coiled = False
            if net is not None:
                ys, xs = np.nonzero(m)
                extent = float(np.hypot(np.ptp(xs), np.ptp(ys)))
                self.model.coiled = bool(
                    extent < 0.7 * 1.1 * len(net['pts'])
                    or cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max() > self._two_bodies())
            judge = lambda Z: pat.score(pat.profile(A, Z))
            if anchor is not None:            # a body drawn by hand: that is the line here
                self.model.prepare(m)
                X, q = anchor.copy(), self.model.quality(anchor)
                if (np.linalg.norm(X[0] - Xprev[-1]) + np.linalg.norm(X[-1] - Xprev[0])
                        < np.linalg.norm(X[0] - Xprev[0]) + np.linalg.norm(X[-1] - Xprev[-1])):
                    self.events.append(int(i))        # the labels were the other way round until here
                    self._turned.add(int(i))
                Xprev = Xpp = X
                rr_wait, rr_fail = 3, 0       # and nothing may re-route it right away
                recent_m.clear(); recent_s.clear(); recent_v.clear()
            else:
                X, q = self.model.fit(m, Xprev + 0.5 * (Xprev - Xpp), Xprev, maxiter=60)
            if anchor is None and q[0] < 0.75:
                X2, q2 = self.model.fit(m, Xprev, Xprev, maxiter=150)
                if q2[0] > q[0]:
                    X, q = X2, q2
            sX = judge(X)
            if anchor is None and recent_s and np.isfinite(sX) and sX < np.median(recent_s) - 0.3:
                # sudden loss of pattern match: try again without the tip attraction
                X2, q2 = self.model.fit(m, Xprev, Xprev, maxiter=100, use_tips=False)
                s2 = judge(X2)
                if np.isfinite(s2) and s2 > sX + 0.1 and q2[0] > q[0] - 0.03:
                    X, q, sX = X2, q2, s2
            # Re-routing an end is the expensive step. After a failed attempt, wait a few
            # frames before trying again: in a knot the same hopeless routes would otherwise
            # be recomputed in every frame.
            changed = False
            if rr_wait > 0:
                rr_wait -= 1
            else:
                self.model.rr_tried = False
                if getattr(self, 'rough', False):
                    # a rough first track (to be redone with the network): re-routing an end
                    # is by far the most expensive step, so only a short attempt now and then
                    X, q, changed = reroute(self.model, m, X, q, judge=judge, maxiter=60, ks=(0, 10),
                                            Lmax=self._max_length())
                    rr_wait = 12
                else:
                    X, q, changed = reroute(self.model, m, X, q, judge=judge, Lmax=self._max_length())
                if getattr(self, 'rough', False):
                    pass
                elif self.model.rr_tried and not changed:
                    rr_fail += 1
                    rr_wait = min(2 * rr_fail, 8)
                else:
                    rr_fail = 0
            if i % 6 == 0 and anchor is None:      # (costs a skeleton of the outline each time)
                X, q = self._unfold(m, X, q)
                X, q = self._shorten(m, X, q)
            if net is not None and anchor is None and (i % 3 == 0 or i <= start + 3):
                X, q = self._follow_net(m, net, X, q)
            z = pat.profile(A, X)
            mg = pat.margin(z)
            sX = pat.score(z)
            if np.isfinite(sX):
                recent_s.append(sX)
            self.CL[i] = X * SCALE
            self.Q[i] = q
            self.PM[i] = mg
            self.ES[i] = self._end_states(m, X)
            self.NC[i], nv = self._net_conf(net, X)
            if nv:
                recent_v.append((i, nv))
            if i % 5 == 0:
                pat.update(z, mg)
            if np.isfinite(mg):
                recent_m.append((i, mg))
            # sustained contradiction with the pattern -> relabel that stretch
            by_pattern = len(recent_m) >= 60 and np.median([v for _, v in recent_m]) < -0.25
            by_network = len(recent_v) >= 40 and np.mean([v for _, v in recent_v]) < -0.5
            # after a correction, wait 10 s before allowing the next one: in a knot the
            # evidence can flip back and forth, and a label that alternates is worse than none
            if (by_pattern or by_network) and i - last_fix >= int(10 * self.fps):
                last_fix = i
                onset = recent_v[0][0] if by_network else recent_m[0][0]
                self.CL[onset:i + 1] = self.CL[onset:i + 1, ::-1]
                self.PM[onset:i + 1] = -self.PM[onset:i + 1]
                self.ES[onset:i + 1] = self.ES[onset:i + 1][:, [2, 3, 0, 1]]
                self.NC[onset:i + 1] = self.NC[onset:i + 1][:, ::-1]
                self.events.append(int(onset))
                X = X[::-1].copy()
                Xprev = Xprev[::-1].copy()
                recent_m.clear()
                recent_s.clear()
                recent_v.clear()
            Xpp, Xprev = Xprev, X
            if progress and (i - start) % every == 0:
                progress(i, (i - start) / (time.time() - t0 + 1e-9), s, m, X)
        return stop

    # ---- corrections -------------------------------------------------------------------
    def swap_from(self, i):
        self.CL[i:] = self.CL[i:, ::-1]
        self.PM[i:] = -self.PM[i:]
        self.ES[i:] = self.ES[i:][:, [2, 3, 0, 1]]
        self.NC[i:] = self.NC[i:][:, ::-1]
        if self.pat is not None:
            self.pat.flip()

    def flip_range(self, a, b):
        """Exchange head and tail for frames a .. b-1."""
        self.CL[a:b] = self.CL[a:b, ::-1]
        self.PM[a:b] = -self.PM[a:b]
        self.ES[a:b] = self.ES[a:b][:, [2, 3, 0, 1]]
        self.NC[a:b] = self.NC[a:b][:, ::-1]

    def fix_identity(self, frames, correct):
        """Make head/tail agree with hand-checked frames.
        frames: checked frame numbers; correct: True where the track's labels are right there.
        Between a right and a wrong checked frame the labels must change somewhere: that
        frame is taken to be a recorded automatic correction, else the frame where the two
        ends exchange places most clearly, else the midpoint. Returns the relabelled ranges."""
        o = np.argsort(frames)
        fr, ok = np.asarray(frames, int)[o], np.asarray(correct, bool)[o]
        if len(fr) == 0:
            return []
        C = self.CL.astype(float)
        h, t = C[:, 0], C[:, -1]
        with np.errstate(invalid='ignore'):
            stay = np.linalg.norm(h[1:] - h[:-1], axis=1) + np.linalg.norm(t[1:] - t[:-1], axis=1)
            cross = np.linalg.norm(h[1:] - t[:-1], axis=1) + np.linalg.norm(t[1:] - h[:-1], axis=1)
        gain = np.nan_to_num(stay - cross, nan=-1e9)      # > 0: ends exchanged between i and i+1
        width = 2 * (self.R or 9.0) * SCALE
        cuts = []
        for k in range(len(fr) - 1):
            if ok[k] == ok[k + 1] or fr[k + 1] <= fr[k]:
                continue
            a, b = fr[k], fr[k + 1]
            ev = [e for e in self.events if a < e <= b]
            j = a + int(np.argmax(gain[a:b]))
            if ev:
                cut = ev[len(ev) // 2]
            elif gain[j] > width:
                cut = j + 1
            else:
                cut = (a + b + 1) // 2
            cuts.append(int(cut))
        edges = [0] + cuts + [self.nfr]
        wrong = not ok[0]
        ranges = []
        for a, b in zip(edges[:-1], edges[1:]):
            if wrong and b > a:
                self.flip_range(a, b)
                ranges.append((a, b))
            wrong = not wrong
        self.events = []                      # earlier automatic corrections are superseded
        if self.pat is not None:
            self.pat.reset()
        return ranges

    def activity_job(self):
        """Everything measure_activity() needs, so that it can run beside the window."""
        return dict(path=self.path, size=self.size, bg=self.bg, roi=self.roi, thr=self.thr,
                    wall_zone=self.wall_zone, static=self.static, fps=self.fps, nfr=self.nfr,
                    tracked=np.isfinite(self.CL[:, 0, 0]), CL=self.CL.copy())

    def clear_from(self, i):
        self.CL[i:] = np.nan
        self.Q[i:] = np.nan
        self.PM[i:] = np.nan
        self.ES[i:] = np.nan
        self.NC[i:] = np.nan
        self.AC[i:] = np.nan
        self.MC[i:] = np.nan
        self.events = [e for e in self.events if e < i]

    # ---- persistence -------------------------------------------------------------------
    def save(self, fn, extra=None):
        d = dict(video=self.path, npts=self.npts, thr=self.thr, CL=self.CL, Q=self.Q,
                 PM=self.PM, ES=self.ES, NC=self.NC, AC=self.AC, MC=self.MC, events=np.array(self.events, int),
                 pat_buf=self.pat.state() if self.pat is not None else np.zeros((0, 1)),
                 fps=self.fps, bg=self.bg if self.bg is not None else np.zeros(0),
                 circle=np.array(self.circle if self.circle is not None else [np.nan] * 3, float),
                 wall=np.asarray(self.wall if self.wall is not None else [np.nan], float),
                 static=(self.static if self.static is not None else np.zeros(0)).astype(np.float16),
                 static0=(self.static0 if self.static0 is not None else np.zeros(0)).astype(np.float16),
                 R=np.nan if self.R is None else self.R,
                 L0=np.nan if self.L0 is None else self.L0,
                 wmax0=np.nan if self.wmax0 is None else self.wmax0,
                 rprof=np.zeros(0) if self.rprof is None else np.asarray(self.rprof, float))
        d.update(extra or {})
        np.savez_compressed(fn, **d)

    @classmethod
    def load(cls, fn, video=None):
        D = np.load(fn, allow_pickle=True)
        tr = cls(video or str(D['video']), int(D['npts']), float(D['thr']))
        n = min(tr.nfr, len(D['CL']))
        tr.CL[:n], tr.Q[:n] = D['CL'][:n], D['Q'][:n]
        if D['bg'].size:
            tr.bg = D['bg'].astype(np.float32)
            tr.roi, tr.circle = dish_roi(tr.bg)
            w = np.atleast_1d(D['wall']).astype(float) if 'wall' in D.files else np.array([np.nan])
            if np.all(np.isfinite(w)):                    # older projects: no wall
                tr.wall = w
                tr.roi, tr.circle, tr.wall_zone = dish_roi(tr.bg, w)
            if 'static' in D.files and D['static'].size:
                tr.static = D['static'].astype(np.float32)
                tr.static0 = (D['static0'] if 'static0' in D.files and D['static0'].size else D['static']).astype(np.float32)
        if np.isfinite(D['R']):
            tr.R, tr.L0 = float(D['R']), float(D['L0'])
            if 'wmax0' in D.files and np.isfinite(D['wmax0']):
                tr.wmax0 = float(D['wmax0'])
            if 'rprof' in D.files and D['rprof'].size == tr.npts:
                tr.rprof = D['rprof'].astype(float)
        if 'PM' in D.files:
            tr.PM[:n] = D['PM'][:n]
            tr.events = [int(e) for e in D['events']]
        if 'NC' in D.files:
            tr.NC[:n] = D['NC'][:n]
        if 'AC' in D.files:
            tr.AC[:n] = D['AC'][:n]
        if 'MC' in D.files:
            tr.MC[:n] = D['MC'][:n]
        if 'ES' in D.files:
            tr.ES[:n] = D['ES'][:n]
        tr._ensure_model()
        if tr.pat is not None and 'pat_buf' in D.files and D['pat_buf'].shape[0]:
            tr.pat.set_state(D['pat_buf'])
        extra = {k: D[k] for k in D.files if k not in
                 ('video', 'npts', 'thr', 'CL', 'Q', 'fps', 'bg', 'circle', 'wall', 'static', 'static0', 'wmax0', 'rprof', 'R', 'L0', 'PM',
                  'events', 'pat_buf', 'ES', 'NC', 'AC', 'MC')}
        if 'lab_frames' in extra and 'lab_pts' in extra:
            tr.set_anchors(extra['lab_frames'], extra['lab_pts'])
        return tr, extra
