"""Model-based centreline fitting for a self-overlapping worm.

The worm is a chain of N points with a tapered radius profile. Each frame the
chain is fitted to the binary body mask by minimising

    E = w_cov  * coverage   (every mask pixel lies inside the model tube)
      + w_in   * inside     (centreline points stay well inside the mask)
      + w_eq   * spacing    (equal segment lengths)
      + w_len  * length     (weak prior on total length; worm can contract)
      + w_bend * bending    (smoothness)
      + w_temp * temporal   (stay close to the previous frame's fit)

Because the model is a 1-D chain that may cross itself, overlaps and loops are
handled naturally, and head/tail identity is carried by temporal continuity.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize


def radius_profile(n, R, taper=0.12, rmin=0.35):
    s = np.linspace(0, 1, n)
    t = np.minimum(s, 1 - s) / taper
    return R * np.clip(rmin + (1 - rmin) * np.sqrt(np.clip(t, 0, 1)), rmin, 1.0)


def resample(path, n):
    path = np.asarray(path, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, path[:, 0]), np.interp(t, d, path[:, 1])]


def walk_skeleton(sk, start, max_len, look=10):
    """Walk along a skeleton from an endpoint, going straight through crossings."""
    h, w = sk.shape
    path = [tuple(start)]
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while len(path) < max_len:
        cy, cx = path[-1]
        recent = set(path[-6:])
        cand = [(cy + dy, cx + dx) for dy, dx in nbrs
                if 0 <= cy + dy < h and 0 <= cx + dx < w and sk[cy + dy, cx + dx]
                and (cy + dy, cx + dx) not in recent]
        if not cand:
            break
        if len(path) > 2:
            ref = np.array(path[max(0, len(path) - look)], float)
            d = np.array([cy, cx], float) - ref
            d /= np.linalg.norm(d) + 1e-9
            score = [np.dot((np.array(c) - [cy, cx]) / np.hypot(*(np.array(c) - [cy, cx])), d)
                     for c in cand]
            nxt = cand[int(np.argmax(score))]
        else:
            nxt = cand[0]
        path.append(nxt)
    return np.array(path)[:, ::-1].astype(float)  # -> (x, y)


def tip_kinds(t, thr=0.25):
    """+1 = head-like, -1 = tail-like, 0 = undecided, for network tips (x, y, conf, head, tail)."""
    if t.shape[1] < 5:
        return np.zeros(len(t), int)
    h, tl = t[:, 3], t[:, 4]
    return np.where((h > 2 * tl) & (h >= thr), 1, np.where((tl > 2 * h) & (tl >= thr), -1, 0))


def _dist(P, X):
    """Distances from every point of P (M, 2) to every point of X (n, 2): (M, n).
    (Same numbers as np.sqrt(((P[:, None] - X[None]) ** 2).sum(-1)), in a quarter of the time:
    this is where the tracker spends most of its time.)"""
    dx = P[:, 0:1] - X[:, 0]
    dy = P[:, 1:2] - X[:, 1]
    dx *= dx
    dy *= dy
    dx += dy
    return np.sqrt(dx, out=dx)


def _add_at(g, k, c):
    """np.add.at(g, k, c) for g (n, 2), in the same order of additions, but much faster."""
    n = len(g)
    idx = np.concatenate([np.arange(n), k])
    g[:, 0] = np.bincount(idx, np.concatenate([g[:, 0], c[:, 0]]), minlength=n)
    g[:, 1] = np.bincount(idx, np.concatenate([g[:, 1], c[:, 1]]), minlength=n)


class WormModel:
    def __init__(self, n=50, R=9.0, L0=None,
                 w_cov=2.5, w_in=1.0, w_eq=4.0, w_len=0.05, w_bend=2.0, w_temp=0.05,
                 inside_frac=0.6, stride=2):
        self.n, self.R, self.L0 = n, R, L0
        self.r = radius_profile(n, R)
        self.rprof = None         # measured half-width along the body (see set_profile)
        self.w = dict(cov=w_cov, inside=w_in, eq=w_eq, len=w_len, bend=w_bend, temp=w_temp)
        self.inside_frac, self.stride = inside_frac, stride
        self.w_tip = 0.5
        self._tips = {}
        self._net = None          # network evidence for the current frame (see nethelper)
        self.w_mid = 1.0
        self.w_ridge = 3.0
        self.coiled = False       # the body lies on itself (set per frame by the tracker): then the
                                  # network's trace leads, and the line may bend as tightly as it does
        self.w_fold = 0.0         # against the line doubling straight back on itself (off: not yet
                                  # shown to help; see the fold term in energy())

    def set_profile(self, rprof):
        """Use a measured half-width along the body (n values, head to tail) instead of the
        same width everywhere. For a worm that is clearly thicker in one part than in the rest:
        with one width for all of it the thick part is never covered by the line, and the fit
        makes up for that by doubling the line back on itself."""
        if rprof is None or len(rprof) != self.n or not np.all(np.isfinite(rprof)):
            self.rprof, self.r = None, radius_profile(self.n, self.R)
            return
        self.rprof = np.asarray(rprof, float)
        self.r = np.maximum(self.rprof, 0.35 * self.R)

    def set_net(self, net):
        self._net = net if (net is not None and len(net['pts']) > 10) else None
        if self._net is not None:                      # the body trace as a ridge to stay on
            rd = cv2.GaussianBlur(np.clip(self._net['mid'], 0, 1).astype(np.float64), (0, 0), 1.2)
            gy, gx = np.gradient(rd)
            self._ridge = (rd, gx, gy)
            self._ridge3 = np.stack([rd, gx, gy])

    def mid_quality(self, X):
        """Fraction of the network's midline that the model curve runs along."""
        if self._net is None:
            return np.nan
        D = _dist(self._net['pts'], X).min(1)
        return float(np.mean(D <= 0.8 * self.R))

    # ---- per-frame field preparation -------------------------------------------------
    def prepare(self, mask):
        dt_in = ndi.distance_transform_edt(mask)
        dt_out = ndi.distance_transform_edt(~mask)
        S = (dt_out - dt_in).astype(np.float64)
        gy, gx = np.gradient(S)
        ys, xs = np.nonzero(mask[::self.stride, ::self.stride])
        P = np.c_[xs * self.stride, ys * self.stride].astype(float)
        self._S, self._gx, self._gy, self._P = S, gx, gy, P
        self._Pfit = P
        if COIL_COVER and self.coiled and self._net is not None and len(P):
            # In a tight coil the gaps between the turns are dark enough to count as outline,
            # so the outline is one solid blob. A thin line that had to cover all of it would
            # have to wind extra loops into the gaps. Only the outline near the network's body
            # trace is then to be covered: that is where the body is.
            tr = (self._net['mid'] > 0.3).astype(np.uint8)
            if tr.shape == mask.shape and tr.any():
                dtr = cv2.distanceTransform(1 - tr, cv2.DIST_L2, 3)
                xi, yi = P[:, 0].astype(int), P[:, 1].astype(int)
                near = dtr[yi, xi] <= 1.3 * self.R
                if near.mean() > 0.4:
                    self._Pfit = P[near]
        self._S3 = np.stack([S, gx, gy])
        self._mask = mask

    def _sample(self, img, X):
        return ndi.map_coordinates(img, [X[:, 1], X[:, 0]], order=1, mode='nearest')

    def _sample3(self, img3, X):
        """Three maps of the same size sampled at the points X in one call (the same values
        as three calls of _sample; the call itself is what costs time here)."""
        n = len(X)
        c = np.repeat(np.arange(3.0), n)
        v = ndi.map_coordinates(img3, [c, np.tile(X[:, 1], 3), np.tile(X[:, 0], 3)], order=1, mode='nearest')
        return v[:n], v[n:2 * n], v[2 * n:]

    # ---- energy and gradient -----------------------------------------------------------
    def energy(self, flat, Xprev):
        X = flat.reshape(-1, 2)
        n, R2, w = self.n, self.R ** 2, self.w
        g = np.zeros_like(X)
        E = 0.0

        # inside term
        sS, sgx, sgy = self._sample3(self._S3, X)
        s = sS + self.inside_frac * self.r
        a = np.maximum(s, 0)
        E += w['inside'] * np.sum(a ** 2) / (n * R2)
        gs = 2 * a / (n * R2) * w['inside']
        g[:, 0] += gs * sgx
        g[:, 1] += gs * sgy

        # coverage term
        P = self._Pfit
        D = _dist(P, X)
        D += 1e-9
        Dr = D - self.r[None]
        k = np.argmin(Dr, axis=1)
        m = np.arange(len(P))
        e = np.maximum(Dr[m, k], 0)
        M = max(len(P), 1)
        E += w['cov'] * np.sum(e ** 2) / (M * R2)
        coef = (2 * e / (M * R2) * w['cov'] / D[m, k])[:, None] * (X[k] - P)
        _add_at(g, k, coef)

        # spacing + length
        d = np.diff(X, axis=0)
        ln = np.linalg.norm(d, axis=1) + 1e-9
        mu = ln.mean()
        u = d / ln[:, None]
        dl = 2 * (ln - mu) / (n - 1) * w['eq'] / R2 * R2 / mu ** 2  # scale-free
        E += w['eq'] * np.mean((ln - mu) ** 2) / mu ** 2
        if self.L0 is not None:
            l0 = self.L0 / (n - 1)
            E += w['len'] * (mu - l0) ** 2 / l0 ** 2
            dl = dl + 2 * (mu - l0) / l0 ** 2 * w['len'] / (n - 1)
        g[1:] += dl[:, None] * u
        g[:-1] -= dl[:, None] * u

        # bending
        B = X[:-2] - 2 * X[1:-1] + X[2:]
        lb = (self.L0 / (n - 1)) if self.L0 else mu
        cb = w['bend'] / ((n - 2) * lb ** 2) * (0.3 if (self.coiled and self._net is not None) else 1.0)
        E += cb * np.sum(B ** 2)
        g[:-2] += 2 * cb * B
        g[1:-1] -= 4 * cb * B
        g[2:] += 2 * cb * B

        # no sharp fold-back: points a few steps apart along the line must not lie on top of
        # each other. A body can lie beside itself or cross itself further along, but it cannot
        # reverse within less than its own width; a line that does is spare length being
        # tucked away (seen when the worm shortens).
        if self.w_fold > 0:
            d0 = 0.9 * self.R
            for k in (3, 4, 5, 6):
                dv = X[k:] - X[:-k]
                dk = np.linalg.norm(dv, axis=1) + 1e-9
                ek = np.maximum(d0 - dk, 0)
                if ek.any():
                    E += self.w_fold * np.sum(ek ** 2) / R2
                    c = (2 * self.w_fold * ek / (R2 * dk))[:, None] * dv
                    g[k:] -= c
                    g[:-k] += c

        # network midline: every midline pixel should have the model curve running along it
        if self._net is not None and self.w_mid > 0:
            P2 = self._net['pts']
            D2 = _dist(P2, X)
            D2 += 1e-9
            k2 = np.argmin(D2, axis=1)
            m2 = np.arange(len(P2))
            e2 = np.maximum(D2[m2, k2] - 0.6 * self.R, 0)
            E += self.w_mid * np.sum(e2 ** 2) / (len(P2) * R2)
            c2 = (2 * e2 / (len(P2) * R2) * self.w_mid / D2[m2, k2])[:, None] * (X[k2] - P2)
            _add_at(g, k2, c2)

        # ... and the model curve should lie on the trace, not between two turns of a coil
        if self._net is not None and self.w_ridge > 0:
            srd, srgx, srgy = self._sample3(self._ridge3, X)
            er = np.maximum(0.6 - srd, 0)
            wr = self.w_ridge * (8.0 / 3.0 if self.coiled else 1.0)
            E += wr * np.sum(er ** 2) / n
            cr = -2 * wr * er / n
            g[:, 0] += cr * srgx
            g[:, 1] += cr * srgy

        # free-tip attraction (end points pulled onto uncovered skeleton endpoints)
        for idx, tip in getattr(self, '_tips', {}).items():
            dv = X[idx] - tip
            E += self.w_tip * np.sum(dv ** 2) / R2
            g[idx] += 2 * self.w_tip * dv / R2

        # temporal
        if Xprev is not None and w['temp'] > 0:
            dX = X - Xprev
            E += w['temp'] * np.sum(dX ** 2) / (n * R2)
            g += 2 * w['temp'] * dX / (n * R2)
        return E, g.ravel()

    def assign_tips(self, mask, Xref, max_dist=None, uncovered=None):
        """Find skeleton endpoints that are free body tips not explained by the model
        and assign each to the nearer model end (if within max_dist)."""
        use_net = self._net is not None
        kinds = None
        if use_net:                               # the network's tips replace outline tips
            t = self._net['tips']
            t = t[t[:, 2] >= 0.3]
            tips, kinds = t[:, :2], tip_kinds(t)
        else:
            from skimage.morphology import skeletonize
            sk = skeletonize(mask)
            nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
            tips = np.argwhere(sk & (nb == 1))[:, ::-1].astype(float)
        max_dist = max_dist or 4.0 * self.R
        uncovered = uncovered or 0.6 * self.R
        out = {}
        if len(tips) == 0:
            self._tips = out
            return out
        ends = {0: Xref[0], self.n - 1: Xref[-1]}
        dmodel = np.sqrt(((tips[:, None] - Xref[None]) ** 2).sum(-1)).min(1)
        for idx, e in ends.items():
            other = ends[self.n - 1 - idx if idx == 0 else 0]
            d = np.linalg.norm(tips - e, axis=1)
            do = np.linalg.norm(tips - other, axis=1)
            if use_net:                           # a head-like tip belongs to the head only
                want = 1 if idx == 0 else -1
                ok = (d < max_dist) & (kinds != -want) & ((kinds == want) | (d < do))
            else:
                ok = (d < max_dist) & (d < do) & ((dmodel > uncovered) | (d < 0.5 * self.R))
            if ok.any():
                j = np.where(ok)[0][np.argmin(d[ok])]
                out[idx] = tips[j]
        self._tips = out
        return out

    def fit(self, mask, Xinit, Xprev=None, maxiter=80, use_tips=True):
        self._tips = {}
        if use_tips and Xprev is not None:
            self.assign_tips(mask, Xprev)
        self.prepare(mask)
        res = minimize(self.energy, Xinit.ravel(), args=(Xprev,), jac=True,
                       method='L-BFGS-B', options=dict(maxiter=maxiter))
        X = res.x.reshape(-1, 2)
        return X, self.quality(X)

    # ---- fit quality -------------------------------------------------------------------
    def quality(self, X):
        """coverage: fraction of mask inside the model tube;
        inside: fraction of centreline points inside the mask."""
        P = self._P
        D = _dist(P, X)
        D -= self.r[None]
        cov = float(np.mean(D.min(1) <= 1.5)) if len(P) else 0.0
        ins = float(np.mean(self._sample(self._S, X) < 0))
        return cov, ins


def _order_chain(pix_set, start_near):
    """Order a set of 8-connected skeleton pixels into a chain starting near a point."""
    pix = list(pix_set)
    arr = np.array(pix)
    s = pix[int(np.argmin(((arr - start_near) ** 2).sum(1)))]
    chain, left = [s], set(pix) - {s}
    while left:
        cy, cx = chain[-1]
        nb = [(cy + dy, cx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
              if (cy + dy, cx + dx) in left]
        if not nb:
            break
        nb.sort(key=lambda p: abs(p[0] - cy) + abs(p[1] - cx))
        chain.append(nb[0]); left.discard(nb[0])
    return np.array(chain)


def longest_trail(sk):
    """Longest end-to-end trail through a skeleton graph, each edge used at most once.
    Returns an ordered (x, y) path, or None."""
    from scipy import ndimage as ndi
    sk = sk.astype(bool)
    nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
    junc = sk & (nb >= 3)
    endp = sk & (nb == 1)
    jl, nj = ndi.label(ndi.binary_dilation(junc, np.ones((3, 3))) & sk, np.ones((3, 3)))
    nodes_mask = jl > 0
    el, ne = ndi.label(endp & ~nodes_mask)
    # node ids: junction clusters 1..nj, endpoints nj+1..nj+ne
    node_lab = jl.copy()
    node_lab[el > 0] = el[el > 0] + nj
    node_xy = {i: np.argwhere(node_lab == i).mean(0) for i in range(1, nj + ne + 1)}
    end_ids = list(range(nj + 1, nj + ne + 1))
    segs = sk & ~nodes_mask
    sl, ns = ndi.label(segs, np.ones((3, 3)))
    edges = []
    dil = ndi.grey_dilation(node_lab, size=(3, 3))
    for k in range(1, ns + 1):
        pix = np.argwhere(sl == k)
        touch = sorted(set(dil[tuple(pix.T)]) - {0})
        # endpoint pixels are part of the segment in this labelling: detect them
        ep = [node_lab[tuple(p)] for p in pix if node_lab[tuple(p)] > nj]
        touch = sorted(set(touch) | set(ep))
        if len(touch) == 1:
            touch = touch * 2
        if len(touch) != 2:
            continue
        a, b = touch
        chain = _order_chain(set(map(tuple, pix)), node_xy[a])
        edges.append((a, b, chain, len(chain)))
    if not edges:
        return None
    adj = {}
    for ei, (a, b, _, _) in enumerate(edges):
        adj.setdefault(a, []).append(ei)
        if b != a:
            adj.setdefault(b, []).append(ei)
    best = (0, None)
    anyend = False       # second pass: the trail may stop anywhere (an end hidden in a coil)

    def dfs(node, used, length, route):
        nonlocal best
        if (anyend or node in end_ids) and route and length > best[0]:
            best = (length, list(route))
        for ei in adj.get(node, []):
            if ei in used:
                continue
            a, b, _, l = edges[ei]
            nxt = b if node == a else a
            used.add(ei); route.append((ei, node))
            dfs(nxt, used, length + l, route)
            used.discard(ei); route.pop()

    for s in end_ids:
        dfs(s, set(), 0, [])
    if best[1] is None:                  # only one free end, or none: the worm is coiled up
        anyend = True
        for s in (end_ids or list(adj)):
            dfs(s, set(), 0, [])
    if best[1] is None:
        return None
    pts = []
    for ei, frm in best[1]:
        a, b, chain, _ = edges[ei]
        c = chain if frm == a else chain[::-1]
        pts.extend(c.tolist())
    return np.array(pts)[:, ::-1].astype(float)


# ---- recovery of ends that lost their free tip ---------------------------------------------
def _geodesic(mask, a, b, cost=None):
    from skimage.graph import route_through_array
    if cost is None:
        dt = ndi.distance_transform_edt(mask)
        cost = np.where(mask, 1.0 / (dt + 1.0), 1e3)
    h, w = mask.shape
    pa = (int(np.clip(round(a[1]), 0, h - 1)), int(np.clip(round(a[0]), 0, w - 1)))
    pb = (int(np.clip(round(b[1]), 0, h - 1)), int(np.clip(round(b[0]), 0, w - 1)))
    path, _ = route_through_array(cost, pa, pb, fully_connected=True, geometric=True)
    return np.array(path, float)[:, ::-1]


def free_tips(mask, X, R, uncovered=0.6):
    from skimage.morphology import skeletonize
    sk = skeletonize(mask)
    nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
    tips = np.argwhere(sk & (nb == 1))[:, ::-1].astype(float)
    if len(tips) == 0:
        return tips
    d = np.sqrt(((tips[:, None] - X[None]) ** 2).sum(-1)).min(1)
    return tips[d > uncovered * R]


def score(model, X):
    """Shape/data energy used to compare alternative fits (no temporal or tip terms)."""
    saved = (model.w['temp'], model.w['len'], model.w['bend'], model._tips)
    model.w['temp'], model.w['len'], model._tips = 0.0, 0.5, {}
    model.w['bend'] = 0.25 * saved[2]     # the image decides; smoothness is only a prior
    e = model.energy(X.ravel(), None)[0]
    model.w['temp'], model.w['len'], model.w['bend'], model._tips = saved
    return e


COIL_COVER = True   # WormModel.prepare: in a coil, cover only the outline near the network's trace


def path_length(X):
    return float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())


def reroute(model, mask, X, q, judge=None, maxiter=200, min_gain=0.02, ks=(0, 3, 6, 10, 15, 20),
            Lmax=None):
    """Try re-routing an end to a body tip that the model does not reach.
    Without network evidence the tips are free ends of the outline skeleton; with it
    (model.set_net) they are the network's tip candidates, the path follows the network's
    midline, and a route also counts as better when it runs along more of that midline -
    which is what allows an end lying on or along the body to be followed.
    judge(Z) -> pattern match of a candidate (higher = better, NaN = unknown).
    Lmax: a route longer than this is not a body (it has gone on along something else, such
    as the dish wall) and is not taken.
    Returns (X, q, changed). Assumes model.prepare(mask) was called."""
    n, Rr = model.n, model.R
    net = model._net
    forced = {}
    if net is not None:
        tt = net['tips']
        tt = tt[tt[:, 2] >= 0.3]
        if len(tt) == 0:
            return X, q, False
        kinds_all = tip_kinds(tt)
        t = tt[:, :2]
        used, sat = set(), {}
        for idx in (0, n - 1):                    # ends already sitting on a compatible tip
            want = 1 if idx == 0 else -1
            d = np.linalg.norm(t - X[idx], axis=1)
            for j in np.argsort(d):
                if j not in used and d[j] < 1.2 * Rr and kinds_all[j] != -want:
                    used.add(j); sat[idx] = j
                    break
        rest = [j for j in range(len(t)) if j not in used]
        # an end resting on an undecided tip gives way to a clearly typed tip elsewhere
        rest = [j for j in rest if kinds_all[j] != 0 or len(sat) < 2]
        rest = [j for j in rest if not (kinds_all[j] != 0 and (0 if kinds_all[j] == 1 else n - 1) in sat
                                        and kinds_all[sat[0 if kinds_all[j] == 1 else n - 1]] == kinds_all[j])]
        tips = t[rest]
        forced = {i: kinds_all[j] for i, j in enumerate(rest)}
        strong = {i: tt[j, 2] >= 0.6 and kinds_all[j] != 0 for i, j in enumerate(rest)}
        free_ends = [idx for idx in (0, n - 1) if idx not in sat]
        if len(tips) == 0:
            return X, q, False
        cost = np.where(mask, 1.0 / (0.05 + net['mid']), 1e3)
        m0 = model.mid_quality(X)
    else:
        tips = free_tips(mask, X, Rr)
        free_ends = [0, n - 1]
        cost, m0 = None, np.nan
        if len(tips) == 0:
            return X, q, False
    model.rr_tried = True                         # tells the tracker this frame was expensive
    e0 = score(model, X)
    s0 = judge(X) if judge else np.nan
    cands = []
    for ti, tip in enumerate(tips):
        d0, d1 = np.linalg.norm(tip - X[0]), np.linalg.norm(tip - X[-1])
        if forced.get(ti, 0) != 0:
            sides = (forced[ti] == -1,)           # head-like -> head end, tail-like -> tail end
        elif net is not None and not free_ends:
            continue
        elif len(free_ends) == 1:
            sides = (free_ends[0] != 0,)
        elif abs(d0 - d1) < 3 * Rr and judge is not None and np.isfinite(s0):
            sides = (False, True)
        else:
            sides = (d1 < d0,)
        for flip in sides:
            Y = X[::-1] if flip else X
            for k in ks:
                try:
                    path = _geodesic(mask, tip, Y[k], cost)
                except Exception:
                    continue
                cand = np.vstack([path, Y[k + 1:]])
                if Lmax is not None and path_length(cand) > 1.25 * Lmax and path_length(X) <= Lmax:
                    continue                      # far too long before it is even fitted
                cand = resample(cand, n)
                model._tips = {0: tip}
                res = minimize(model.energy, cand.ravel(), args=(None,), jac=True,
                               method='L-BFGS-B', options=dict(maxiter=maxiter))
                model._tips = {}
                Z = res.x.reshape(-1, 2)
                if Lmax is not None and path_length(Z) > max(Lmax, path_length(X)):
                    continue
                e = score(model, Z)
                cq = model.quality(Z)[0]
                gain = cq >= q[0] + min_gain
                lim = 0.97
                if net is not None:
                    mq = model.mid_quality(Z)
                    near = np.linalg.norm(Z[0] - tip) < 1.5 * Rr
                    gain = (gain or mq >= m0 + 0.03) and near and cq >= q[0] - 0.02
                    if strong.get(ti) and near and cq >= q[0] - 0.02 and mq >= m0 - 0.02:
                        gain, lim = True, 1.05    # a confident, typed tip is evidence by itself
                if not (e < e0 * lim and gain):
                    continue
                Zo = Z[::-1] if flip else Z
                sj = judge(Zo) if judge else np.nan
                if np.isfinite(sj) and np.isfinite(s0) and sj < s0 - 0.15:
                    continue                      # pattern says this route is wrong
                cands.append((sj if np.isfinite(sj) else -1.0, -e, Zo))
    if not cands:
        return X, q, False
    if judge is not None and np.isfinite(s0):
        cands.sort(key=lambda c: (round(c[0], 1), c[1]), reverse=True)
    else:
        cands.sort(key=lambda c: c[1], reverse=True)
    best = cands[0][2]
    return best, model.quality(best), True
