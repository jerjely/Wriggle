"""Tracking engine: background, segmentation, initialisation and frame-to-frame fitting.

Coordinates stored in Tracker.CL are full-resolution pixels; index 0 is always
the head, index -1 the tail.
"""
import time
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import uniform_filter1d

from collections import deque
from .wormseg import (make_background, dish_roi, segment, skeleton_graph_info, SCALE,
                      absorbance)
from .pattern import Pattern
from .wormmodel import WormModel, longest_trail, resample, reroute, tip_kinds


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
        self.R = self.L0 = None
        self.model = None
        self.CL = np.full((self.nfr, npts, 2), np.nan, np.float32)
        self.Q = np.full((self.nfr, 2), np.nan, np.float32)
        self.PM = np.full(self.nfr, np.nan, np.float32)   # pattern margin (>0 = labels ok)
        self.ES = np.full((self.nfr, 4), np.nan, np.float32)  # head U, C, tail U, C
        self.NC = np.full((self.nfr, 2), np.nan, np.float32)  # network tip confidence at head, tail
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
        self.bg = make_background(np.array(samp))
        self.roi, self.circle = dish_roi(self.bg)

    def mask(self, gray):
        return segment(gray, self.bg, self.roi, self.thr)[0]

    def _ensure_model(self):
        if self.model is None and self.R is not None:
            self.model = WormModel(n=self.npts, R=self.R, L0=self.L0)
        if self.pat is None and self.R is not None:
            self.pat = Pattern(self.R)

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
            self.ES[i] = self._end_states(self.mask(g), self.CL[i].astype(float) / SCALE)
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
        m = self.mask(g)
        if m.sum() == 0:
            raise RuntimeError('no worm found in this frame (check the threshold)')
        sk, _, _, _ = skeleton_graph_info(m)
        path = longest_trail(sk)
        if path is None or len(path) < 10:
            raise RuntimeError('could not trace the body in this frame; try another frame')
        path = uniform_filter1d(path, 5, axis=0, mode='nearest')
        if self.R is None:
            self.R = float(np.median(ndi.distance_transform_edt(m)[sk]))
            self.L0 = 1.03 * float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        self._ensure_model()
        self.model.set_net(None)
        X, q = self.model.fit(m, resample(path, self.npts), None, maxiter=400)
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

    # ---- tracking ----------------------------------------------------------------------
    def track(self, start, stop, stop_flag=lambda: False, progress=None, every=5):
        """Track frames start+1 .. stop-1, starting from the fit stored at `start`.
        The darkness pattern along the body judges head/tail: it chooses between
        alternative fits and relabels a stretch whose labels contradict it.
        Returns the last frame processed + 1."""
        self._ensure_model()
        pat = self.pat
        Xprev = Xpp = self.CL[start].astype(float) / SCALE
        recent_s = deque(maxlen=15)       # recent pattern scores
        rr_wait = rr_fail = 0
        last_fix = -10 ** 9
        recent_m = deque(maxlen=90)       # recent (frame, margin)
        recent_v = deque(maxlen=60)       # recent (frame, network vote on the labels)
        t0 = time.time()
        for i in range(start + 1, stop):
            if stop_flag():
                return i
            s, g = self.read(i)
            if g is None:
                return i
            m = self.mask(g)
            if m.sum() == 0:
                self.Q[i] = 0
                continue
            A = self._absorb(g)
            net = self._net(m)
            self.model.set_net(net)
            judge = lambda Z: pat.score(pat.profile(A, Z))
            X, q = self.model.fit(m, Xprev + 0.5 * (Xprev - Xpp), Xprev, maxiter=60)
            if q[0] < 0.75:
                X2, q2 = self.model.fit(m, Xprev, Xprev, maxiter=150)
                if q2[0] > q[0]:
                    X, q = X2, q2
            sX = judge(X)
            if recent_s and np.isfinite(sX) and sX < np.median(recent_s) - 0.3:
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
                X, q, changed = reroute(self.model, m, X, q, judge=judge)
                if self.model.rr_tried and not changed:
                    rr_fail += 1
                    rr_wait = min(2 * rr_fail, 8)
                else:
                    rr_fail = 0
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

    def clear_from(self, i):
        self.CL[i:] = np.nan
        self.Q[i:] = np.nan
        self.PM[i:] = np.nan
        self.ES[i:] = np.nan
        self.NC[i:] = np.nan
        self.events = [e for e in self.events if e < i]

    # ---- persistence -------------------------------------------------------------------
    def save(self, fn, extra=None):
        d = dict(video=self.path, npts=self.npts, thr=self.thr, CL=self.CL, Q=self.Q,
                 PM=self.PM, ES=self.ES, NC=self.NC, events=np.array(self.events, int),
                 pat_buf=self.pat.state() if self.pat is not None else np.zeros((0, 1)),
                 fps=self.fps, bg=self.bg if self.bg is not None else np.zeros(0),
                 circle=np.array(self.circle if self.circle is not None else [np.nan] * 3, float),
                 R=np.nan if self.R is None else self.R,
                 L0=np.nan if self.L0 is None else self.L0)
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
        if np.isfinite(D['R']):
            tr.R, tr.L0 = float(D['R']), float(D['L0'])
        if 'PM' in D.files:
            tr.PM[:n] = D['PM'][:n]
            tr.events = [int(e) for e in D['events']]
        if 'NC' in D.files:
            tr.NC[:n] = D['NC'][:n]
        if 'ES' in D.files:
            tr.ES[:n] = D['ES'][:n]
        tr._ensure_model()
        if tr.pat is not None and 'pat_buf' in D.files and D['pat_buf'].shape[0]:
            tr.pat.set_state(D['pat_buf'])
        extra = {k: D[k] for k in D.files if k not in
                 ('video', 'npts', 'thr', 'CL', 'Q', 'fps', 'bg', 'circle', 'R', 'L0', 'PM',
                  'events', 'pat_buf', 'ES', 'NC')}
        return tr, extra
