"""Training data for WormNet: real frames the tracker got right + synthetic worms.

Synthetic images are made by taking the worm's own texture (absorbance sampled
along and across the body, "straightened"), and painting it along new centreline
shapes, including shapes where the head or tail lies on, under or along the body.
In transmitted light absorbances add, so overlapping strands are summed. The
answer (centreline, head, tail) is known exactly for every synthetic image.
"""
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates, gaussian_filter1d

M = 300          # dense points along the body


def dense(X, m=M):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    s = np.linspace(0, d[-1], m)
    return np.c_[np.interp(s, d, X[:, 0]), np.interp(s, d, X[:, 1])]


def normals(P):
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return np.c_[-t[:, 1], t[:, 0]]


class Source:
    """Reads a Wriggle project + video at a working resolution (full / scale)."""

    def __init__(self, project, video=None, scale=2, log=print):
        from wormtrack.tracker import Tracker
        self.tr, self.extra = Tracker.load(project, video)
        tr = self.tr
        self.scale = scale
        self.size = (tr.W // scale, tr.H // scale)
        self.Rw = tr.R * 4.0 / scale                      # body radius at working res
        self.cap = cv2.VideoCapture(tr.path)
        log('building background at working resolution...')
        idx = np.linspace(0, tr.nfr - 1, 60).astype(int)
        g = np.array([self._gray(i) for i in idx])
        bg = np.percentile(g, 98, axis=0).astype(np.uint8)
        self.bg = np.maximum(bg, cv2.medianBlur(bg, 31 if scale >= 4 else 61)).astype(np.float32)
        E = tr.ES
        free = lambda u, c: (E[:, u] < 1.0) & (E[:, c] < 0.15)
        ok = np.isfinite(tr.CL[:, 0, 0])
        self.tracked = np.flatnonzero(ok)
        self.trusted = np.flatnonzero(ok & free(0, 1) & free(2, 3) & (tr.PM > 0.2)
                                      & (tr.Q[:, 0] > 0.9))
        note = '(both ends free, pattern agrees)'
        if len(self.trusted) < 60:            # e.g. a worm on the wall, whose ends are seldom free
            self.trusted = np.flatnonzero(ok & (tr.Q[:, 0] > 0.88))
            note = '(well-covered frames: too few with both ends free)'
        if len(self.trusted) < 60:
            self.trusted = self.tracked
            note = '(all tracked frames)'
        log(f'{len(self.tracked)} tracked frames, {len(self.trusted)} trusted {note}')

    def _gray(self, i):
        if getattr(self, '_pos', -2) + 1 != int(i):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = self.cap.read()
        self._pos = int(i)
        return cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)[..., 1]

    def absorbance(self, i):
        g = self._gray(i).astype(np.float32)
        return np.clip(np.log((self.bg + 1) / (g + 1)), 0, 3)

    def curve(self, i):
        return dense(self.tr.CL[i].astype(float) / self.scale)

    def random_curve(self, rng):
        return self.curve(int(rng.choice(self.tracked)))

    # ---- straightened textures ---------------------------------------------------------
    def textures(self, n_tex=6, per=90, log=print):
        """Median straightened absorbance strips from trusted frames, one per time window."""
        hw = int(round(1.5 * self.Rw))
        dd = np.arange(-hw, hw + 1)
        out = []
        for win in np.array_split(self.trusted, n_tex):
            if len(win) == 0:
                continue
            strips = []
            for i in win[np.linspace(0, len(win) - 1, min(per, len(win))).astype(int)]:
                A, P = self.absorbance(i), self.curve(i)
                N = normals(P)
                xs = P[:, 0, None] + dd[None] * N[:, 0, None]
                ys = P[:, 1, None] + dd[None] * N[:, 1, None]
                S = map_coordinates(A, [ys, xs], order=1, mode='nearest')
                # points close to a non-neighbouring part of the body are contaminated
                D = np.linalg.norm(P[:, None] - P[None], axis=2)
                far = np.abs(np.arange(M)[:, None] - np.arange(M)[None]) > 0.12 * M
                S[np.where(far, D, 1e9).min(1) < 3.3 * self.Rw] = np.nan
                strips.append(S)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                T = np.nanmedian(np.array(strips), axis=0)
            bad = ~np.isfinite(T).all(1)                  # rows never seen uncontaminated
            if bad.mean() > 0.55:
                continue
            good = np.flatnonzero(~bad)
            for c in range(T.shape[1]):                   # bridge gaps along the body
                T[:, c] = np.interp(np.arange(M), good, T[good, c])
            T = ndi.gaussian_filter1d(T, 1.0, axis=0)
            out.append(T.astype(np.float32))
        log(f'{len(out)} worm textures extracted')
        return out


# ---- shapes ------------------------------------------------------------------------------
def fold_end(P, width, rng):
    """Re-route the first part of the curve so that it lies on / along another part."""
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    f = rng.uniform(0.08, 0.30)
    nf = int(f * M)
    a = P[nf]
    N = normals(P)
    cand = np.arange(nf + int(0.08 * M), M - 5)
    cand = cand[np.linalg.norm(P[cand] - a, axis=1) < 0.5 * f * L]
    if len(cand) == 0:
        return P
    j = int(rng.choice(cand))
    lat = rng.choice([0.0, 1.0], p=[0.25, 0.75]) * rng.uniform(0.35, 1.1) * width * rng.choice([-1, 1])
    step = rng.choice([-1, 1])
    idx = np.clip(j + step * np.arange(nf + 5), nf + 2, M - 1)
    Q = P[idx] + lat * N[idx]
    path = dense(np.vstack([a[None], Q]), 4 * nf)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    path = path[d <= f * L]
    if len(path) < 5:
        return P
    new = np.vstack([path[::-1], P[nf + 1:]])
    new = dense(new)
    return relax(new, width)


def relax(P, width, max_iter=12):
    """Smooth until no bend is tighter than a real worm can make (radius >= ~0.9 width)."""
    for _ in range(max_iter):
        d1 = np.gradient(P, axis=0); d2 = np.gradient(d1, axis=0)
        k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.linalg.norm(d1, axis=1) ** 3 + 1e-9)
        if k[3:-3].max() < 1.0 / (0.9 * width):
            break
        P = dense(gaussian_filter1d(P, 5.0, axis=0, mode='nearest'))
    return P


def random_shape(src, rng, crop):
    P = src.random_curve(rng)
    if rng.random() < 0.5:
        P = P[::-1].copy()                 # which end gets folded (labels flipped back below)
        flipped = True
    else:
        flipped = False
    if rng.random() < 0.65:
        P = fold_end(P, 2 * src.Rw, rng)
    if flipped:
        P = P[::-1].copy()
    # random rotation / mirror / length scale, centred in the crop
    th = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(th), np.sin(th)
    P = (P - P.mean(0)) @ np.array([[c, -s], [s, c]]) * rng.uniform(0.9, 1.1)
    if rng.random() < 0.5:
        P[:, 0] *= -1
    return P + crop / 2 + rng.uniform(-0.06, 0.06, 2) * crop


# ---- rendering ---------------------------------------------------------------------------
def render(P, T, crop, rng, nchunk=10):
    """Paint texture T (M x (2hw+1)) along curve P; overlapping strands add."""
    hw = (T.shape[1] - 1) // 2
    A = np.zeros((crop, crop), np.float32)
    tan = np.gradient(P, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    edges = np.linspace(0, M - 1, nchunk + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = max(a - 1, 0), min(b + 1, M - 1)
        seg = P[lo:hi + 1]
        x0, y0 = np.floor(seg.min(0) - hw - 2).astype(int)
        x1, y1 = np.ceil(seg.max(0) + hw + 2).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, crop), min(y1, crop)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        px = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
        D = np.linalg.norm(px[:, None] - seg[None].astype(np.float32), axis=2)
        k = D.argmin(1) + lo
        inside = (k >= a) & ((k < b) | (b == M - 1))
        v = px - P[k]
        lat = v[:, 0] * -tan[k, 1] + v[:, 1] * tan[k, 0]
        along = (v * tan[k]).sum(1)
        # rounded caps at the two ends, nothing beyond half a width
        cap = ((k == 0) & (along < 0)) | ((k == M - 1) & (along > 0))
        step = np.linalg.norm(P[min(a + 1, M - 1)] - P[max(min(a + 1, M - 1) - 1, 0)]) + 1e-6
        endpt = (k == 0) | (k == M - 1)
        # rounded tips: the allowed half-width shrinks to zero over the last ~0.8 hw
        e = np.minimum(k, M - 1 - k) * step / (1.1 * hw)
        lim = hw * np.where(e < 1, 0.75 * np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)), 1.0)
        ok = inside & (np.abs(lat) <= lim) & ~cap & (endpt | (np.abs(along) <= step + 0.75))
        val = T[k[ok], np.clip(np.round(lat[ok]).astype(int) + hw, 0, 2 * hw)]
        A[yy.ravel()[ok], xx.ravel()[ok]] += val
    return A


def targets(P, crop, Rw):
    """midline, head, tail heat maps and body-coordinate map (0 head .. 1 tail)."""
    ras = np.zeros((crop, crop), bool)
    sval = np.zeros((crop, crop), np.float32)
    Pd = dense(P, 4 * M)
    xi = np.clip(np.round(Pd[:, 0]).astype(int), 0, crop - 1)
    yi = np.clip(np.round(Pd[:, 1]).astype(int), 0, crop - 1)
    ras[yi, xi] = True
    sval[yi, xi] = np.linspace(0, 1, len(Pd))
    dist, (iy, ix) = ndi.distance_transform_edt(~ras, return_indices=True)
    mid = np.exp(-dist ** 2 / (2 * (0.3 * Rw) ** 2))
    coord = sval[iy, ix]
    yy, xx = np.mgrid[:crop, :crop]
    g = lambda p: np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * (0.5 * Rw) ** 2))
    return np.stack([mid, g(P[0]), g(P[-1]), coord]).astype(np.float32)


def degrade(A, rng):
    A = A * rng.uniform(0.8, 1.2)
    A = cv2.GaussianBlur(A, (0, 0), rng.uniform(0.6, 1.4))
    A = A + rng.normal(0, rng.uniform(0.01, 0.04), A.shape).astype(np.float32)
    low = cv2.resize(rng.normal(0, 0.03, (4, 4)).astype(np.float32), A.shape[::-1],
                     interpolation=cv2.INTER_CUBIC)
    return np.clip(A + low, 0, 3).astype(np.float32)


def synth_sample(src, tex, rng, crop):
    P = random_shape(src, rng, crop)
    T = tex[int(rng.integers(len(tex)))]
    if rng.random() < 0.5:                       # small shift of the pattern along the body
        sh = int(rng.integers(-12, 13))
        T = np.roll(T, sh, axis=0)
    f = rng.uniform(1.0, 1.3)                    # body thickness varies with contraction
    w = T.shape[1]
    Tw = cv2.resize(T, (int(round(w * f)) // 2 * 2 + 1, T.shape[0]), interpolation=cv2.INTER_LINEAR)
    o = (Tw.shape[1] - w) // 2
    T = np.ascontiguousarray(Tw[:, o:o + w])
    A = degrade(render(P, T, crop, rng), rng)
    return A, targets(P, crop, src.Rw)


def crop_at(A, centre, crop):
    x0 = int(round(centre[0] - crop / 2)); y0 = int(round(centre[1] - crop / 2))
    out = np.zeros((crop, crop), np.float32)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + crop, A.shape[1]), min(y0 + crop, A.shape[0])
    out[ys - y0:ye - y0, xs - x0:xe - x0] = A[ys:ye, xs:xe]
    return out, np.array([x0, y0], float)


def real_sample(src, rng, crop, frame=None):
    i = int(rng.choice(src.trusted)) if frame is None else frame
    A, P = src.absorbance(i), src.curve(i)
    c = P.mean(0) + rng.uniform(-0.06, 0.06, 2) * crop
    a, off = crop_at(A, c, crop)
    P = P - off
    k = int(rng.integers(4))                     # rotate by k*90 deg, maybe mirror
    a = np.rot90(a, k).copy()
    for _ in range(k):
        P = np.c_[P[:, 1], crop - 1 - P[:, 0]]
    if rng.random() < 0.5:
        a = a[:, ::-1].copy(); P[:, 0] = crop - 1 - P[:, 0]
    return np.clip(a * rng.uniform(0.9, 1.1), 0, 3), targets(P, crop, src.Rw)


# ---- self-contained training pack (no video needed for training) ----------------------------
def spline_curve(pts, m=M):
    """Smooth curve through hand-clicked points (head first), m points, equal spacing."""
    from scipy.interpolate import splprep, splev
    pts = np.asarray(pts, float)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-3]
    pts = pts[keep]
    if len(pts) < 4:
        return dense(pts, m)
    tck, _ = splprep(pts.T, s=0, k=3)
    return dense(np.array(splev(np.linspace(0, 1, 4 * m), tck)).T, m)


def make_pack(src, fn, crop, n_real=600, n_curves=3000, log=print):
    tex = src.textures(log=log)
    rng = np.random.default_rng(0)
    cs = int(crop * 1.2) // 2 * 2
    fr = np.sort(rng.choice(src.trusted, min(n_real, len(src.trusted)), replace=False))
    imgs = np.zeros((len(fr), cs, cs), np.uint8)
    cur = np.zeros((len(fr), M, 2), np.float32)
    for j, i in enumerate(fr):
        A, P = src.absorbance(int(i)), src.curve(int(i))
        a, off = crop_at(A, P.mean(0), cs)
        imgs[j] = np.clip(a / 3 * 255, 0, 255)
        cur[j] = P - off
        if j % 100 == 0:
            log(f'real samples {j}/{len(fr)}')
    cf = np.sort(rng.choice(src.tracked, min(n_curves, len(src.tracked)), replace=False))
    curves = np.array([src.curve(int(i)) - src.curve(int(i)).mean(0) for i in cf], np.float32)
    # hand-labelled frames (Wriggle "Labelling"): every fourth is held out for testing
    ex = src.extra
    lf = np.asarray(ex['lab_frames'], int) if 'lab_frames' in ex else np.zeros(0, int)
    lab_img = np.zeros((len(lf), cs, cs), np.uint8)
    lab_cur = np.zeros((len(lf), M, 2), np.float32)
    for j, i in enumerate(lf):
        p = np.asarray(ex['lab_pts'][j], float)
        P = spline_curve(p[np.isfinite(p[:, 0])] / src.scale)
        a, off = crop_at(src.absorbance(int(i)), P.mean(0), cs)
        lab_img[j] = np.clip(a / 3 * 255, 0, 255)
        lab_cur[j] = P - off
    lab_hold = (np.arange(len(lf)) % 4) == 3
    log(f'{len(lf)} hand-labelled frames ({int(lab_hold.sum())} held out for testing)')
    np.savez_compressed(fn, tex=np.array(tex), real_img=imgs, real_curve=cur, real_frames=fr,
                        curves=curves, Rw=src.Rw, scale=src.scale, crop=crop,
                        lab_img=lab_img, lab_curve=lab_cur, lab_hold=lab_hold, lab_frames=lf)
    log(f'saved {fn}')


class Pack:
    def __init__(self, fn):
        D = np.load(fn)
        self.tex = list(D['tex'])
        self.real_img, self.real_curve = D['real_img'], D['real_curve']
        self.curves = D['curves']
        self.Rw, self.scale, self.crop = float(D['Rw']), int(D['scale']), int(D['crop'])
        if 'lab_img' in D.files and len(D['lab_img']):
            self.lab_img, self.lab_curve = D['lab_img'], D['lab_curve']
            self.lab_train = np.flatnonzero(~D['lab_hold'])
            self.lab_test = np.flatnonzero(D['lab_hold'])
        else:
            self.lab_img = self.lab_curve = None
            self.lab_train = self.lab_test = np.zeros(0, int)

    def random_curve(self, rng):
        return self.curves[int(rng.integers(len(self.curves)))].astype(float)

    def synth(self, rng):
        return synth_sample(self, self.tex, rng, self.crop)

    def _stored(self, img, cur, rng, augment=True):
        A = img.astype(np.float32) / 255 * 3
        P = cur.astype(float)
        cs, crop = A.shape[0], self.crop
        o = rng.integers(0, cs - crop + 1, 2) if augment else np.array([(cs - crop) // 2] * 2)
        a = A[o[1]:o[1] + crop, o[0]:o[0] + crop]
        P = P - o
        if augment:
            k = int(rng.integers(4))
            a = np.rot90(a, k).copy()
            for _ in range(k):
                P = np.c_[P[:, 1], crop - 1 - P[:, 0]]
            if rng.random() < 0.5:
                a = a[:, ::-1].copy(); P[:, 0] = crop - 1 - P[:, 0]
            a = np.clip(a * rng.uniform(0.9, 1.1), 0, 3)
        return np.ascontiguousarray(a), targets(P, crop, self.Rw), P

    def real(self, rng):
        j = int(rng.integers(len(self.real_img)))
        return self._stored(self.real_img[j], self.real_curve[j], rng)[:2]

    def labelled(self, rng):
        j = int(rng.choice(self.lab_train))
        return self._stored(self.lab_img[j], self.lab_curve[j], rng)[:2]

    def holdout(self):
        rng = np.random.default_rng(0)
        return [self._stored(self.lab_img[j], self.lab_curve[j], rng, augment=False)
                for j in self.lab_test]
