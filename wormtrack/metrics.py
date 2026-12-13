"""Per-frame body, head and tail metrics from centrelines (index 0 = head)."""
import warnings
import numpy as np
from scipy.signal import find_peaks

HEAD_FRAC = 0.08   # head segment = front 8 % of the body
NECK_FRAC = 0.16   # neck point used as the head's base / body-frame reference


def _ang(v):
    return np.arctan2(v[..., 1], v[..., 0])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _segments(valid):
    idx = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    return list(zip(idx[::2], idx[1::2]))


def _unwrap_deg(a):
    """Unwrap a radian angle series with NaN gaps; each run centred near 0 deg."""
    out = np.full_like(a, np.nan)
    for s, e in _segments(np.isfinite(a)):
        u = np.unwrap(a[s:e])
        u -= 2 * np.pi * np.round(np.median(u) / (2 * np.pi))
        out[s:e] = u
    return np.degrees(out)


def _end_angle(X, end_dir, axis_dir, ih, inn, mid):
    """Angle of an end segment to the body axis, in degrees. The two directions alone give it
    only up to a full turn; the bends of the body between them say which turn it is, so a
    worm that curls its head right round reads e.g. 200 deg, and nothing depends on the
    frames before. X[:, 0] is the end in question."""
    raw = _wrap(end_dir - axis_dir)
    with np.errstate(invalid='ignore'):
        st = max(ih, 1)                                  # chords as long as the end segment
        j = np.arange(0, mid + 1, st)
        t = np.unwrap(_ang(X[:, j[:-1]] - X[:, j[1:]]), axis=1)       # directions pointing to the end
        along = t[:, 0] - t[:, j[:-1] >= inn].mean(1)
        out = raw + 2 * np.pi * np.round((along - raw) / (2 * np.pi))
    return np.degrees(out)


def _nanmovmean(x, w, axis=0):
    if w <= 1:
        return x
    x = np.moveaxis(x, axis, 0)
    v = np.isfinite(x)
    xs = np.where(v, x, 0.0)
    pad = [(w // 2, w - 1 - w // 2)] + [(0, 0)] * (x.ndim - 1)
    cs = np.cumsum(np.pad(xs, pad), axis=0)
    cn = np.cumsum(np.pad(v.astype(float), pad), axis=0)
    cs = np.concatenate([np.zeros_like(cs[:1]), cs])
    cn = np.concatenate([np.zeros_like(cn[:1]), cn])
    s = cs[w:] - cs[:-w]
    c = cn[w:] - cn[:-w]
    out = np.where(v, s / np.maximum(c, 1), np.nan)
    return np.moveaxis(out, 0, axis)


def _speed(p, fps, k):
    v = np.full(len(p), np.nan)
    v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps / k
    return v


def moved_distance(MC, fps, dmin):
    """Distance moved so far, per frame, from the centre of the body outline.
    The centre always trembles a little, and adding that up would give a still worm a long
    path. So the path is counted in steps: only when the (one-second averaged) centre has got
    further than dmin from where the last step ended does that stretch count, and the next
    step starts there. Movements smaller than dmin are ignored."""
    n = len(MC)
    D = np.full(n, np.nan)
    C = _nanmovmean(np.asarray(MC, float), max(1, int(round(fps))), axis=0)
    ok = np.isfinite(C[:, 0])
    if not ok.any():
        return D
    anchor, total = None, 0.0
    for i in np.flatnonzero(ok):
        if anchor is None:
            anchor = C[i]
        else:
            d = float(np.hypot(*(C[i] - anchor)))
            if d >= dmin:
                total += d
                anchor = C[i]
        D[i] = total
    return D


def compute(CL, fps, px_per_mm=None, width_px=72.0, smooth_s=0.2, ES=None, NC=None, AC=None, MC=None):
    """CL: (frames, npts, 2) full-res px, NaN where untracked.
    Returns dict of per-frame arrays. Units: mm if px_per_mm is given, else px."""
    k = px_per_mm or 1.0
    n = CL.shape[1]
    w = max(1, int(round(smooth_s * fps)))
    X = _nanmovmean(CL.astype(float), w, axis=0)       # light temporal smoothing
    ih = int(round(HEAD_FRAC * (n - 1)))
    inn = int(round(NECK_FRAC * (n - 1)))
    mid = (n - 1) // 2

    head_dir = _ang(X[:, 0] - X[:, ih])
    tail_dir = _ang(X[:, -1] - X[:, -1 - ih])
    body_h = _ang(X[:, inn] - X[:, mid])                # body axis pointing to the head
    body_t = _ang(X[:, -1 - inn] - X[:, mid])           # body axis pointing to the tail
    neck_h = _ang(X[:, ih] - X[:, inn])
    neck_t = _ang(X[:, -1 - ih] - X[:, -1 - inn])

    M = {}
    M['length'] = np.linalg.norm(np.diff(CL, axis=1), axis=2).sum(1) / k
    M['length'][~np.isfinite(CL[:, 0, 0])] = np.nan
    # body shape, from the unsmoothed centreline
    C = CL.astype(float)
    Lpx = np.linalg.norm(np.diff(C, axis=1), axis=2).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        # straightness: head-to-tail distance / body length (1 = stretched out, 0 = ends together)
        M['straightness'] = np.linalg.norm(C[:, 0] - C[:, -1], axis=1) / Lpx
        # compactness: 1 - spread of the body about its centre relative to a straight body of
        # the same length (0 = stretched out, higher = more balled up)
        rg = np.sqrt(((C - C.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
        ref = Lpx * np.sqrt((n + 1) / (12.0 * (n - 1)))     # same number of points on a straight line
        M['compactness'] = np.clip(1.0 - rg / ref, 0, 1)
    # coiling: how many full turns the body makes in total (all bends added up, whatever
    # their direction). 0 = straight, 0.5 = a U, 1 = one closed loop, 2 = a double coil.
    Cs = _nanmovmean(C, 5, axis=1)
    d = np.diff(Cs[:, 2:-2], axis=1)
    ang = np.arctan2(d[..., 1], d[..., 0])
    turn = np.abs(_wrap(np.diff(ang, axis=1)))
    # the two ends are left out of the sum (their direction is noisy); scale up for them
    M['coiling'] = np.where(np.isfinite(C[:, 0, 0]),
                            np.nansum(turn, axis=1) / (2 * np.pi) * (n - 1) / (n - 5), np.nan)
    M['head_angle'] = _end_angle(X, head_dir, body_h, ih, inn, mid)
    M['tail_angle'] = _end_angle(X[:, ::-1], tail_dir, body_t, ih, inn, n - 1 - mid)
    M['head_bend'] = np.degrees(_wrap(head_dir - neck_h))
    M['tail_bend'] = np.degrees(_wrap(tail_dir - neck_t))
    M['head_speed'] = _speed(X[:, 0], fps, k)
    M['tail_speed'] = _speed(X[:, -1], fps, k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        M['centroid_speed'] = _speed(np.nanmean(X, axis=1), fps, k)
    M['head_rel_speed'] = _speed(X[:, 0] - X[:, inn], fps, k)
    M['tail_rel_speed'] = _speed(X[:, -1] - X[:, -1 - inn], fps, k)
    thr = 0.6 * width_px
    q1, q3 = int(0.25 * n), int(0.75 * n)
    dh = np.linalg.norm(CL[:, q1:] - CL[:, :1], axis=2).min(1)
    dt = np.linalg.norm(CL[:, :q3] - CL[:, -1:], axis=2).min(1)
    M['head_hidden'] = dh < thr
    M['tail_hidden'] = dt < thr
    if ES is not None:
        # image-based test (see tracker.end_state): an end counts as visible only when
        # it is a free tip of the silhouette - background ahead of it, nothing unexplained
        # beside it. Otherwise its position is where the model stopped, not where it is.
        for nm, (iu, ic) in (('head', (0, 1)), ('tail', (2, 3))):
            have = np.isfinite(ES[:, ic])
            free = (ES[:, iu] < 1.0) & (ES[:, ic] < 0.15)
            M[f'{nm}_hidden'] = np.where(have, ~free, M[f'{nm}_hidden'])
    if NC is not None:
        # network evidence: an end also counts as seen when the network found a tip there,
        # even if it lies on or along the body
        for j, nm in enumerate(('head', 'tail')):
            have = np.isfinite(NC[:, j])
            M[f'{nm}_hidden'] = np.where(have, M[f'{nm}_hidden'] & ~(NC[:, j] >= 0.5),
                                         M[f'{nm}_hidden'])
    M['valid'] = np.isfinite(CL[:, 0, 0])
    M['unit'] = 'mm' if px_per_mm else 'px'
    M['k'] = k                                           # px per unit
    # activity: % of the body outline that was not body one second earlier (from the outline
    # alone, so it does not depend on the fitted line or on the tips)
    M['activity'] = (100.0 * np.asarray(AC, float) if AC is not None and len(AC) == len(CL)
                     else np.full(len(CL), np.nan))
    # distance moved: path of the outline's centre, ignoring movements under 3 % of body length
    if MC is not None and len(MC) == len(CL):
        Lpx = np.nanmedian(M['length']) * k if np.isfinite(M['length']).any() else np.nan
        dmin = 0.03 * Lpx if np.isfinite(Lpx) else 0.5 * width_px     # 3 % of the body length
        M['distance'] = moved_distance(MC, fps, dmin) / k
        M['centre_x'], M['centre_y'] = np.asarray(MC, float)[:, 0] / k, np.asarray(MC, float)[:, 1] / k
    else:
        M['distance'] = np.full(len(CL), np.nan)
        M['centre_x'] = M['centre_y'] = np.full(len(CL), np.nan)
    return M


def sweeps(angle, fps, prominence=20.0):
    sm = _nanmovmean(angle, max(1, int(fps / 3)))
    s = np.nan_to_num(sm, nan=np.nanmedian(sm) if np.isfinite(sm).any() else 0)
    p1, _ = find_peaks(s, prominence=prominence, distance=int(fps / 2))
    p2, _ = find_peaks(-s, prominence=prominence, distance=int(fps / 2))
    return np.sort(np.r_[p1, p2])


def exclusion_mask(M, mode, ranges=None):
    """Frames to leave out. mode: 'none' | 'head' | 'tail' | 'either' (tip not seen);
    ranges: stretches left out by hand, as (first frame, last frame) pairs."""
    if mode == 'head':
        ex = M['head_hidden'].copy()
    elif mode == 'tail':
        ex = M['tail_hidden'].copy()
    elif mode == 'either':
        ex = M['head_hidden'] | M['tail_hidden']
    else:
        ex = np.zeros_like(M['valid'])
    if ranges is not None:
        for a, b in np.asarray(ranges, int).reshape(-1, 2):
            ex[max(int(a), 0):int(b) + 1] = True
    return ex


ACTIVE_ABOVE = 5.0        # % of the body per second: above this a frame counts as 'active'


def distance_in(M, sa):
    """(distance moved, net displacement) over the frames sa. Steps that end in a frame left
    out are not counted."""
    D = M['distance']
    step = np.diff(D, prepend=np.nan)
    m = sa & np.isfinite(step)
    idx = np.flatnonzero(sa & np.isfinite(M['centre_x']))
    if not np.isfinite(D[sa]).any() or len(idx) < 2:
        return np.nan, np.nan
    net = float(np.hypot(M['centre_x'][idx[-1]] - M['centre_x'][idx[0]], M['centre_y'][idx[-1]] - M['centre_y'][idx[0]]))
    return float(step[m].sum()), net


def activity_rows(M, sa, fps=None):
    rows = []
    dist, net = distance_in(M, sa)
    if np.isfinite(dist):
        u = M['unit']
        rows.append(('Distance moved', f'{dist:.1f}', u))
        if fps and sa.sum() > fps:
            rows.append(('Distance moved per minute', f'{dist / (sa.sum() / fps) * 60:.1f}', f'{u}/min'))
        rows.append(('Net displacement (start to end)', f'{net:.1f}', u))
    a = M['activity'][sa]
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return rows
    return rows + [('Activity, median', f'{np.median(a):.1f}', '% of body per s'),
            ('Activity, 95th pct', f'{np.percentile(a, 95):.1f}', '% of body per s'),
            (f'Time active (activity above {ACTIVE_ABOVE:.0f} %)', f'{100 * np.mean(a > ACTIVE_ABOVE):.0f}', '% of time')]


def summarize(M, sel, fps, exclude=None, manual=None):
    """Summary rows (name, value, unit) for frames where sel & valid & ~exclude.
    Activity needs no tips, so it only leaves out the stretches excluded by hand (manual)."""
    u = M['unit']
    s0 = sel & M['valid']
    n0 = int(s0.sum())
    if exclude is None:
        exclude = np.zeros_like(s0)
    s = s0 & ~exclude
    nf = int(s.sum())
    rows = [('Frames in range', f'{n0}', ''),
            ('Head tip seen', f"{100 * (~M['head_hidden'][s0]).mean():.0f}" if n0 else '–', '% of range'),
            ('Tail tip seen', f"{100 * (~M['tail_hidden'][s0]).mean():.0f}" if n0 else '–', '% of range'),
            ('Both ends seen', f"{100 * (~(M['head_hidden'] | M['tail_hidden'])[s0]).mean():.0f}"
             if n0 else '–', '% of range'),
            ('Frames excluded', f'{n0 - nf}', ''),
            ('Frames analysed', f'{nf}', ''), ('Duration analysed', f'{nf / fps:.1f}', 's')]
    rows += activity_rows(M, s0 & ~manual if manual is not None else s0, fps)
    if nf < 2:
        return rows
    dur = nf / fps

    def med(x, m):
        x = x[m]
        x = x[np.isfinite(x)]
        return np.median(x) if len(x) else np.nan

    def p95(x, m):
        x = x[m]
        x = x[np.isfinite(x)]
        return np.percentile(x, 95) if len(x) else np.nan

    hv, tv = s & ~M['head_hidden'], s & ~M['tail_hidden']
    both = hv & tv
    rows += [
        ('Straightness, median (both ends seen)', f"{med(M['straightness'], both):.2f}", '0-1'),
        ('Straightness, 5–95 % (both ends seen)',
         (f"{np.nanpercentile(M['straightness'][both], 5):.2f}–"
          f"{np.nanpercentile(M['straightness'][both], 95):.2f}") if both.any() else '–', '0-1'),
        ('Coiling, median', f"{med(M['coiling'], s):.2f}", 'turns'),
        ('Coiling, 5–95 %', f"{np.nanpercentile(M['coiling'][s], 5):.2f}–"
                            f"{np.nanpercentile(M['coiling'][s], 95):.2f}", 'turns'),
        ('Compactness, median', f"{med(M['compactness'], s):.2f}", '0-1'),
        ('Compactness, 5–95 %', f"{np.nanpercentile(M['compactness'][s], 5):.2f}–"
                                f"{np.nanpercentile(M['compactness'][s], 95):.2f}", '0-1'),
    ]
    rows += [
        ('Body length, median', f"{med(M['length'], s):.2f}", u),
        ('Body length, median (both ends seen)',
         f"{med(M['length'], s & ~M['head_hidden'] & ~M['tail_hidden']):.2f}", u),
        ('Body length, 5–95 %', f"{np.nanpercentile(M['length'][s], 5):.2f}–"
                                f"{np.nanpercentile(M['length'][s], 95):.2f}", u),
        ('|Head angle|, median (tip seen)', f"{med(np.abs(M['head_angle']), hv):.0f}", 'deg'),
        ('|Tail angle|, median (tip seen)', f"{med(np.abs(M['tail_angle']), tv):.0f}", 'deg'),
        ('Head speed, median (tip seen)', f"{med(M['head_speed'], hv):.2f}", f'{u}/s'),
        ('Tail speed, median (tip seen)', f"{med(M['tail_speed'], tv):.2f}", f'{u}/s'),
        ('Head speed, 95th pct', f"{p95(M['head_speed'], hv):.2f}", f'{u}/s'),
        ('Tail speed, 95th pct', f"{p95(M['tail_speed'], tv):.2f}", f'{u}/s'),
        ('Head speed rel. to body, median', f"{med(M['head_rel_speed'], hv):.2f}", f'{u}/s'),
        ('Tail speed rel. to body, median', f"{med(M['tail_rel_speed'], tv):.2f}", f'{u}/s'),
        ('Centroid speed, median', f"{med(M['centroid_speed'], s):.2f}", f'{u}/s'),
    ]
    for nm in ('head', 'tail'):
        a = np.where(s, M[f'{nm}_angle'], np.nan)
        rows.append((f'{nm.capitalize()} sweeps (>20°)', f'{len(sweeps(a, fps)) / dur * 60:.1f}',
                     '/min'))
    return rows


COLUMNS = ['activity', 'distance', 'centre_x', 'centre_y', 'length', 'straightness', 'compactness', 'coiling', 'head_angle', 'tail_angle', 'head_bend', 'tail_bend', 'head_speed',
           'tail_speed', 'head_rel_speed', 'tail_rel_speed', 'centroid_speed',
           'head_hidden', 'tail_hidden']


def validate(CL, frames, head, tail, width_px, px_per_mm=None, hidden=None):
    """Compare manual clicks with the track. frames: (n,), head/tail: (n, 2) full-res px
    (NaN = end not visible / skipped). Returns (rows, per-frame dict)."""
    k = px_per_mm or 1.0
    u = 'mm' if px_per_mm else 'px'
    frames = np.asarray(frames, int)
    H, T = CL[frames, 0].astype(float), CL[frames, -1].astype(float)
    hc, tc = np.asarray(head, float), np.asarray(tail, float)
    d = lambda a, b: np.linalg.norm(a - b, axis=1)
    hh, ht, tt, th = d(hc, H), d(hc, T), d(tc, T), d(tc, H)
    both = np.isfinite(hh) & np.isfinite(tt)
    onlyh = np.isfinite(hh) & ~np.isfinite(tt)
    onlyt = np.isfinite(tt) & ~np.isfinite(hh)
    ident = np.full(len(frames), np.nan)
    ident[both] = (hh + tt)[both] <= (ht + th)[both]
    ident[onlyh] = hh[onlyh] <= ht[onlyh]
    ident[onlyt] = tt[onlyt] <= th[onlyt]
    tracked = np.isfinite(H[:, 0])
    ident[~tracked] = np.nan
    n = int(np.isfinite(ident).sum())
    rows = [('Validation: frames scored', f'{n}', '')]
    if n:
        ok = ident == 1
        rows.append(('Validation: head/tail identity correct', f'{100 * np.nanmean(ident):.0f}',
                     f'% ({int(np.nansum(ident))}/{n})'))
        for nm, e in (('head', hh), ('tail', tt)):
            m = np.isfinite(e) & ok
            if m.any():
                rows += [(f'Validation: {nm} position error, median', f'{np.median(e[m]) / k:.2f}', u),
                         (f'Validation: {nm} position error, 90th pct',
                          f'{np.percentile(e[m], 90) / k:.2f}', u),
                         (f'Validation: {nm} within one body width',
                          f'{100 * np.mean(e[m] <= width_px):.0f}', f'% of {int(m.sum())}')]
    if hidden is not None and n:
        # does the "tip seen" flag tell good positions from bad ones?
        for nm, e, hid in (('head', hh, hidden[0][frames]), ('tail', tt, hidden[1][frames])):
            for lab, m in (('seen', ~hid), ('not seen', hid)):
                m = m & np.isfinite(e) & (ident == 1)
                if m.any():
                    rows.append((f'Validation: {nm} within one body width, tip {lab}',
                                 f'{100 * np.mean(e[m] <= width_px):.0f}', f'% of {int(m.sum())}'))
    err = np.fmax(np.where(ident == 1, hh, ht), np.where(ident == 1, tt, th))
    bad = (ident == 0) | (err > width_px)
    return rows, dict(ident=ident, head_err=hh, tail_err=tt, bad=bad & tracked)


# ---- where in the dish (rings from the centre, as in a Sholl analysis) ------------------
def dish_radius_fraction(P, circle, wall=None):
    """Distance of the points P (frames x 2, full-res px) from the dish centre, as a fraction of
    the dish floor's radius: 0 = centre, 1 = the inner wall. circle = (cx, cy, r) of the rim at
    working resolution (as saved in the project); wall = the inner wall line as a fraction of the
    rim (find_wall), or None: the floor is then taken to end at 88 % of the rim."""
    from .wormseg import _wall_radius
    cx, cy, r = [4.0 * float(v) for v in circle[:3]]        # working res (1/4) -> full res
    P = np.asarray(P, float)
    dx, dy = P[..., 0] - cx, P[..., 1] - cy
    rw = (_wall_radius(wall, np.arctan2(dy, dx)) if wall is not None and np.size(wall) else 0.88) * r
    return np.hypot(dx, dy) / rw


def dish_xy(P, circle, rfrac):
    """Positions relative to the dish centre in units of the floor radius (for a map of where
    the animal was): the point's direction, at its distance rfrac."""
    cx, cy = 4.0 * float(circle[0]), 4.0 * float(circle[1])
    d = np.asarray(P, float) - [cx, cy]
    with np.errstate(invalid='ignore', divide='ignore'):
        return d * (np.asarray(rfrac, float) / np.hypot(d[:, 0], d[:, 1]))[:, None]


def ring_edges(n, equal_area=False):
    """Edges of n rings from the centre (0) to the wall (1). Equal width, or equal area (each ring
    then covers the same share of the floor, so a worm wandering at random spends the same
    time in each)."""
    k = np.arange(n + 1) / n
    return np.sqrt(k) if equal_area else k


def ring_occupancy(rfrac, sel, n=5, equal_area=False):
    """% of the selected frames spent in each ring (the outermost also takes in the frames on
    the wall itself, beyond 1)."""
    e = ring_edges(n, equal_area)
    r = np.asarray(rfrac, float)[sel]
    r = r[np.isfinite(r)]
    if not len(r):
        return np.full(n, np.nan), 0
    idx = np.clip(np.searchsorted(e, r, side='right') - 1, 0, n - 1)
    return 100.0 * np.bincount(idx, minlength=n) / len(r), len(r)


# ---- head exploration behavior: the body lies still while the head moves about ------------------------
SEARCH_DEFAULTS = dict(rear_max=0.04, head_min=0.04, min_s=3.0, gap_s=1.5)


def search_signals(CL, fps, head_hidden=None):
    """Per frame: (movement of the rear half, path of the head tip), both in body lengths per
    second, over about 2 s. The rear half's movement is the median over its points, so a
    tail that waves a little does not count as moving."""
    CL = np.asarray(CL, float)
    nf, n = CL.shape[:2]
    rear = np.full(nf, np.nan)
    head = np.full(nf, np.nan)
    if nf < 3 or not np.isfinite(CL[:, 0, 0]).any():
        return rear, head
    X = _nanmovmean(CL, max(1, int(round(0.2 * fps))), axis=0)
    L = np.nanmedian(np.linalg.norm(np.diff(CL, axis=1), axis=2).sum(1))
    w = max(2, int(round(fps)))
    h = w // 2
    if nf > 2 * h + 1:
        post = X[:, n // 2:]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rear[h:nf - h] = np.nanmedian(np.linalg.norm(post[2 * h:] - post[:nf - 2 * h], axis=2), axis=1) / L
    rear = _nanmovmean(rear, 2 * w)
    step = np.r_[np.nan, np.linalg.norm(np.diff(X[:, 0], axis=0), axis=1)]
    step[step > 0.05 * L] = np.nan                  # a jump of the fitted tip, not a movement
    if head_hidden is not None:
        step = np.where(np.asarray(head_hidden, bool), np.nan, step)
    seen = _nanmovmean(np.isfinite(step).astype(float), 2 * w)
    head = np.where(seen > 0.6, _nanmovmean(step, 2 * w) * fps / L, np.nan)
    return rear, head


def search_bouts(CL, fps, head_hidden=None, rear_max=0.04, head_min=0.04, min_s=3.0, gap_s=1.5):
    """Stretches of head exploration behavior: the rear half of the body moves less than rear_max body
    lengths per second while the head tip covers more than head_min body lengths per second.
    Stretches closer than gap_s are joined; shorter than min_s are dropped.
    Returns a list of (first frame, last frame)."""
    rear, head = search_signals(CL, fps, head_hidden)
    with np.errstate(invalid='ignore'):
        m = (rear < rear_max) & (head > head_min)
    idx = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    out = []
    for a, b in zip(idx[::2], idx[1::2]):
        if out and a - out[-1][1] <= gap_s * fps:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(int(a), int(b) - 1) for a, b in out if b - a >= min_s * fps]


def bouts_mask(bouts, n):
    m = np.zeros(n, bool)
    for a, b in np.asarray(bouts, int).reshape(-1, 2):
        m[max(int(a), 0):int(b) + 1] = True
    return m


def search_rows(bouts, sel, valid, fps):
    """Summary rows for head exploration within the selected frames."""
    s = sel & valid
    n = int(s.sum())
    if not n:
        return []
    m = bouts_mask(bouts, len(sel)) & s
    inside = [(a, b) for a, b in np.asarray(bouts, int).reshape(-1, 2) if s[a:b + 1].any()]
    durs = [m[a:b + 1].sum() / fps for a, b in inside]
    rows = [('Head exploration behavior', f'{100 * m.sum() / n:.1f}', '% of time'),
            ('Head exploration behavior, bouts', f'{len(inside)}', f'{len(inside) / (n / fps) * 60:.2f} per min')]
    if durs:
        rows.append(('Head exploration behavior, bout length, median', f'{np.median(durs):.1f}', 's'))
    return rows


# ---- locomotion endpoints from the path of the body centre ----------------------------------
# As in zebrafish behaviour studies (e.g. Audira et al. 2022, Biology 11:969, Table A1 and
# sections 2.4-2.5): the path is sampled at a fixed interval, and speed, turning, meandering,
# thigmotaxis, the time in a central area, a correlation-type fractal dimension and a turning
# entropy are taken from it. Speeds are in body lengths per second for the thresholds, so the
# same settings suit any magnification.
LOCO_DEFAULTS = dict(dt=1.0, freeze_below=0.005, rapid_above=0.05, centre_frac=0.5)


def path_samples(M, sa, fps, dt=1.0):
    """Body-centre positions (unit of M) every dt seconds within the selected frames; a
    position in a frame left out breaks the path there (NaN)."""
    step = max(1, int(round(dt * fps)))
    idx = np.flatnonzero(sa)
    if len(idx) < 2 * step:
        return np.zeros((0, 2)), np.zeros(0, int)
    fr = np.arange(idx[0], idx[-1] + 1, step)
    P = np.c_[M['centre_x'][fr], M['centre_y'][fr]].astype(float)
    P[~sa[fr]] = np.nan
    return P, fr


def locomotion(M, sa, fps, p=None):
    """Endpoints from the path of the body centre within the selected frames:
    avg_speed       distance moved (as in "Distance moved") / time, unit/s
    freezing, moving, rapid  % of the sampled intervals with a speed below freeze_below,
                    between, and above rapid_above (body lengths per second)
    ang_vel         mean change of the direction of movement, °/s, between successive
                    intervals in which the animal moved (not freezing): the direction of a
                    still animal is only noise
    meandering      total turning / distance moved over those intervals, °/unit
    thigmotaxis     mean distance of the body centre from the dish centre, unit and % of the
                    floor radius
    centre_time     % of time in the central area (radius centre_frac of the floor radius)
    fractal_dim     correlation-type dimension of the step lengths: the slope of log C(r) against
                    log r, C(r) = share of steps longer than r, over small r (Audira et al. 2022)
    entropy         H(2) of the turning angles: share of turns above / below 90° (bits, 0-1)"""
    p = dict(LOCO_DEFAULTS, **(p or {}))
    out = {}
    unit = M.get('unit', 'px')
    sa = np.asarray(sa, bool) & np.isfinite(M['centre_x'])
    n = int(sa.sum())
    if n < 2 * fps:
        return out
    L = np.nanmedian(M['length']) if np.isfinite(M['length']).any() else np.nan
    dist, _ = distance_in(M, sa)
    out['avg_speed'] = dist / (n / fps) if np.isfinite(dist) else np.nan
    P, fr = path_samples(M, sa, fps, p['dt'])
    if len(P) >= 3 and np.isfinite(L) and L > 0:
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)          # step lengths, unit
        ok = np.isfinite(d)
        v = d / p['dt'] / L                                       # body lengths per second
        if ok.any():
            out['freezing'] = 100.0 * float(np.mean(v[ok] < p['freeze_below']))
            out['rapid'] = 100.0 * float(np.mean(v[ok] > p['rapid_above']))
            out['moving'] = 100.0 - out['freezing'] - out['rapid']
        # direction of each step; turning between successive moving steps
        mv = ok & (v >= p['freeze_below'])
        V = np.diff(P, axis=0)
        th = np.arctan2(V[:, 1], V[:, 0])
        both = mv[1:] & mv[:-1]
        turn = np.abs(np.angle(np.exp(1j * (th[1:] - th[:-1]))))[both]    # radians, 0..pi
        if len(turn):
            out['ang_vel'] = float(np.degrees(turn).mean() / p['dt'])
            dd = d[1:][both]
            out['meandering'] = float(np.degrees(turn).sum() / dd.sum()) if dd.sum() > 0 else np.nan
            m1 = int((turn > np.pi / 2).sum())
            q = np.array([m1, len(turn) - m1], float) / len(turn)
            q = q[q > 0]
            out['entropy'] = float(-(q * np.log2(q)).sum())
        dpos = d[ok & (d > 0)]
        if len(dpos) >= 10:
            # small r: from the 5th to the 50th percentile of the step lengths
            r = np.logspace(np.log10(np.percentile(dpos, 5)), np.log10(np.percentile(dpos, 50)), 12)
            C = np.array([np.mean(dpos > x) for x in r])
            g = C > 0
            if g.sum() >= 3 and np.ptp(np.log(r[g])) > 0:
                out['fractal_dim'] = float(abs(np.polyfit(np.log(r[g]), np.log(C[g]), 1)[0]))
    # where in the dish
    r = M.get('dish_r')
    c = M.get('dish_c')
    if r is not None and c is not None:
        rr = np.asarray(r, float)[sa]
        good = np.isfinite(rr)
        if good.any():
            dx = M['centre_x'][sa] - c[0]
            dy = M['centre_y'][sa] - c[1]
            dc = np.hypot(dx, dy)[good]
            out['thigmotaxis'] = float(np.mean(dc))
            out['thigmotaxis_pct'] = 100.0 * float(np.mean(np.minimum(rr[good], 1.0)))
            out['centre_time'] = 100.0 * float(np.mean(rr[good] < p['centre_frac']))
    out['unit'] = unit
    return out


def locomotion_rows(M, sa, fps, p=None):
    p = dict(LOCO_DEFAULTS, **(p or {}))
    o = locomotion(M, sa, fps, p)
    if not o:
        return []
    u = o['unit']
    f = lambda k, fmt='{:.2f}': fmt.format(o[k]) if k in o and np.isfinite(o[k]) else '–'
    rows = [('Average speed (distance moved / time)', f('avg_speed', '{:.3f}'), f'{u}/s')]
    if 'freezing' in o:
        rows += [(f'Freezing time movement ratio (centre slower than {p["freeze_below"]:g} body lengths/s)',
                  f('freezing', '{:.1f}'), f'% of {p["dt"]:g}-s intervals'),
                 ('Movement time ratio (between)', f('moving', '{:.1f}'), '% of intervals'),
                 (f'Rapid movement time ratio (faster than {p["rapid_above"]:g} body lengths/s)',
                  f('rapid', '{:.1f}'), '% of intervals')]
    rows += [('Average angular velocity (while moving)', f('ang_vel', '{:.1f}'), '°/s'),
             ('Meandering (while moving)', f('meandering', '{:.2f}'), f'°/{u}'),
             ('Thigmotaxis: mean distance from the dish centre', f('thigmotaxis', '{:.2f}'), u),
             ('Thigmotaxis: mean distance from the dish centre', f('thigmotaxis_pct', '{:.0f}'), '% of the radius'),
             (f'Time in the central area (inner {100 * p["centre_frac"]:.0f} % of the radius)',
              f('centre_time', '{:.1f}'), '% of time'),
             ('Fractal dimension (step lengths)', f('fractal_dim', '{:.3f}'), ''),
             ('Entropy of turning (H2)', f('entropy', '{:.3f}'), 'bits')]
    return rows
