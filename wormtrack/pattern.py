"""Body-fixed darkness pattern (gut contents) used to judge head/tail orientation.

The absorbance profile along the centreline is stable over minutes and differs
between the head half and the tail half. Comparing a frame's profile with a
slowly updated reference, in both orientations, tells whether the labels are
right, independently of frame-to-frame continuity.
"""
from collections import deque
import numpy as np
from scipy.ndimage import map_coordinates

NS = 100          # samples along the body
MAXBUF = 200      # reference = median of the last MAXBUF accepted profiles


class Pattern:
    def __init__(self, R):
        self.R = R
        self.buf = deque(maxlen=MAXBUF)
        self.ref = None
        self.n_updates = 0

    # ---- sampling ----------------------------------------------------------------------
    def profile(self, A, X):
        """Normalised absorbance along centreline X (quarter-res coords) on blurred
        absorbance image A. NaN where the body overlaps a non-neighbouring part."""
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        s = np.linspace(0, d[-1], NS)
        Y = np.c_[np.interp(s, d, X[:, 0]), np.interp(s, d, X[:, 1])]
        p = map_coordinates(A, [Y[:, 1], Y[:, 0]], order=1, mode='nearest').astype(float)
        D = np.linalg.norm(Y[:, None] - Y[None], axis=2)
        idx = np.arange(NS)
        far = np.abs(idx[:, None] - idx[None]) > 0.12 * NS
        p[np.where(far, D, 1e9).min(1) <= 2.2 * self.R] = np.nan
        if np.isfinite(p).sum() < 0.3 * NS:
            return np.full(NS, np.nan)
        return (p - np.nanmean(p)) / (np.nanstd(p) + 1e-9)

    # ---- matching ----------------------------------------------------------------------
    @staticmethod
    def _best(z, r, max_shift):
        out = np.nan
        for sh in range(-max_shift, max_shift + 1, 2):
            a = z[max(0, sh):NS + min(0, sh)]
            b = r[max(0, -sh):NS + min(0, -sh)]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 0.3 * NS:
                c = np.corrcoef(a[m], b[m])[0, 1]
                if not np.isfinite(out) or c > out:
                    out = c
        return out

    def score(self, z, max_shift=8):
        """Match of profile z to the reference in the current orientation."""
        if self.ref is None:
            return np.nan
        return self._best(z, self.ref, max_shift)

    def margin(self, z, max_shift=15):
        """> 0: labels agree with the pattern; < 0: the reversed labelling fits better."""
        if self.ref is None:
            return np.nan
        return self._best(z, self.ref, max_shift) - self._best(z, self.ref[::-1], max_shift)

    # ---- reference maintenance ---------------------------------------------------------
    def update(self, z, margin):
        if not np.isfinite(z).any():
            return
        if self.n_updates >= 20 and not (np.isfinite(margin) and margin > 0.2):
            return
        self.buf.append(z)
        self.n_updates += 1
        self._rebuild()

    def _rebuild(self):
        if not self.buf:
            self.ref = None
            return
        B = np.array(self.buf)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                self.ref = np.nanmedian(B, axis=0)

    def flip(self):
        self.buf = deque([b[::-1].copy() for b in self.buf], maxlen=MAXBUF)
        self._rebuild()

    def reset(self):
        self.buf.clear()
        self.ref = None
        self.n_updates = 0

    def state(self):
        return np.array(self.buf) if self.buf else np.zeros((0, NS))

    def set_state(self, B):
        self.buf = deque([b for b in np.asarray(B, float)], maxlen=MAXBUF)
        self.n_updates = len(self.buf) + (20 if len(self.buf) else 0)
        self._rebuild()
