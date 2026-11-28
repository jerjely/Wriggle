import cv2, numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SCALE = 4  # work at 1/4 resolution

def make_background(samples_gray):
    bg = np.percentile(samples_gray, 98, axis=0).astype(np.uint8)
    return np.maximum(bg, cv2.medianBlur(bg, 31)).astype(np.float32)

def _wall_radius(wall, th):
    """Radius of the wall line (as a fraction of the rim circle) at the angles th."""
    c = np.atleast_1d(np.asarray(wall, float))
    if c.size < 5:
        return np.full(np.shape(th), c[0])
    return c[0] + c[1] * np.cos(th) + c[2] * np.sin(th) + c[3] * np.cos(2 * th) + c[4] * np.sin(2 * th)


def dish_roi(bg, wall=None):
    """Search area inside the dish (Hough circle on the background).
    wall: where the inner wall line runs (see find_wall). With it, the search area reaches just
    past that line, so a worm lying against the wall is seen whole (the line itself is
    taken out by segment()). Without it (projects made before this
    existed) the area ends at 88 % of the rim.
    Returns (roi, circle), or (roi, circle, wall zone) when a wall is given."""
    g = cv2.GaussianBlur(bg.astype(np.uint8), (5, 5), 0)
    h, w = g.shape
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 1000, param1=60, param2=40,
                         minRadius=int(0.3*h), maxRadius=int(0.55*h))
    if c is None:
        cx, cy, r = w/2, h/2, 0.4*h
    else:
        cx, cy, r = c[0, 0]
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(xx - cx, yy - cy)
    if wall is None or not np.all(np.isfinite(wall)) or np.atleast_1d(wall)[0] <= 0:
        return rr < 0.88 * r, (cx, cy, r)
    rw = _wall_radius(wall, np.arctan2(yy - cy, xx - cx)) * r
    # a worm lying on the wall is seen beyond the line where wall and floor meet (the wall
    # leans outward in the picture), so the area goes on to just inside the rim
    # wall zone: 1 = near the wall, 2 = on the wall line itself
    zone = (rr > rw - 8).astype(np.uint8)
    zone[np.abs(rr - rw) <= 2.5] = 2
    return rr < np.maximum(rw + 3.0, 0.965 * r), (cx, cy, r), zone


def wall_background(samples_gray, bg, circle, span_deg=80):
    """Background for the wall zone (outside 80 % of the rim), where the general one fails.
    The general background has thin dark lines removed, so that a worm staying in one place
    does not become part of it. At the wall that does two kinds of harm: the wall's own rings
    are then detected as body, and a worm lying against the dark wall is not removed after
    all. The wall looks much the same all the way round, though. So here each pixel takes
    the median, over an 80-degree arc at the same distance from the centre, of the brightest
    it gets during the video: the rings stay in the background and cancel, while a worm lying
    along a shorter arc than half of that is taken out."""
    cx, cy, r = [float(v) for v in circle]
    raw = np.percentile(samples_gray, 98, axis=0).astype(np.float32)
    h, w = raw.shape
    nr, nth = int(1.08 * r), 720
    pol = cv2.warpPolar(raw, (nr, nth), (cx, cy), nr, cv2.WARP_POLAR_LINEAR)
    k = int(span_deg / 360 * nth) | 1
    med = ndi.median_filter(pol, size=(k, 1), mode='wrap')
    back = cv2.warpPolar(med, (w, h), (cx, cy), nr, cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP)
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(xx - cx, yy - cy)
    t = np.clip((rr - 0.80 * r) / (0.03 * r), 0, 1) * (rr < 1.03 * r)      # soft inner edge
    return (bg * (1 - t) + back * t).astype(np.float32)


def find_wall(samples_gray, bg, circle):
    """Where the dish's inner wall line runs: five numbers giving its radius, as a fraction
    of the rim circle, at every angle (the line is not exactly concentric with the rim, and
    slightly oval). None if no such line is found.
    The wall shows as a thin dark ring that is in every frame but not in the background
    (which has thin lines removed). At each angle the strongest ring between 80 and 100 % of
    the rim is taken; a worm covers only part of the circle and is outvoted by the fit."""
    cx, cy, r = [float(v) for v in circle]
    med = np.median(samples_gray[::max(1, len(samples_gray) // 25)], axis=0).astype(np.float32)
    a = absorbance(cv2.GaussianBlur(med, (3, 3), 0), bg)
    nr, nth = int(1.05 * r), 720
    pol = cv2.warpPolar(a, (nr, nth), (cx, cy), nr, cv2.WARP_POLAR_LINEAR)     # rows: angle
    lo, hi = int(0.80 * r), int(1.0 * r)
    prof = np.median(pol, axis=0)
    k0 = lo + int(np.argmax(prof[lo:hi]))
    if prof[k0] < 0.12:
        return None
    band = pol[:, max(lo, k0 - 14):min(hi, k0 + 15)]          # the line wanders a few pixels
    kk = max(lo, k0 - 14) + np.argmax(band, axis=1).astype(float)
    ok = band.max(axis=1) > 0.5 * prof[k0]
    th = np.arange(nth) * 2 * np.pi / nth
    B = np.c_[np.ones(nth), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]
    if ok.sum() < nth // 3:
        return np.array([k0 / r, 0, 0, 0, 0])
    for _ in range(4):                                         # fit, dropping what does not fit
        c = np.linalg.lstsq(B[ok], kk[ok], rcond=None)[0]
        res = np.abs(B @ c - kk)
        ok = (band.max(axis=1) > 0.5 * prof[k0]) & (res < max(2.0, 2.5 * np.median(res[ok])))
        if ok.sum() < nth // 3:
            break
    return c / r


def absorbance(gray, bg):
    return np.log((bg + 1.0) / (gray.astype(np.float32) + 1.0))

def static_thin(samples_gray, bg, width=7):
    """Thin dark things that never move: the dish's wall line, scratches, specks. They are
    not in the background (which has thin lines removed, so that a worm that stays in one
    place does not vanish), so they would be detected as body and stick to a worm that
    touches them. Per pixel, the darkness that is there in at least 80 % of the frames, minus
    whatever of it is as thick as a body, is returned; segment() takes it off."""
    step = max(1, len(samples_gray) // 40)
    A = np.array([absorbance(cv2.GaussianBlur(g, (3, 3), 0), bg) for g in samples_gray[::step]])
    S = np.percentile(A, 20, axis=0).astype(np.float32)
    thick = cv2.morphologyEx(S, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    return np.clip(S - thick, 0, None).astype(np.float32)


def segment(gray, bg, roi, thr=0.25, min_area=300, wall_zone=None, static=None, near=None):
    """near: points (x, y) at working resolution where the worm is known to be (the fitted line
    of the previous frame, or the user's click). The dark object lying under / nearest to them
    is taken; without them, or when that object is too small, the largest one."""
    a = absorbance(cv2.GaussianBlur(gray, (3, 3), 0), bg)
    if static is not None:
        a = a - static
    m = (a > thr) & roi
    if wall_zone is not None:                # at the wall: drop the thin wall line, keep the body
        mu = m.astype(np.uint8)
        mo = cv2.morphologyEx(mu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        # ... and a part of the body that is stretched thin along the wall: whatever is thicker
        # than the wall line and hangs together with a piece of full body width
        soft = cv2.morphologyEx(mu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
        seed = np.where(wall_zone > 0, mo, m)
        m = ndi.binary_propagation(seed, mask=np.where(wall_zone > 0, soft | mo, m))
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    if n == 0:
        return np.zeros_like(m), a
    sizes = ndi.sum(m, lab, range(1, n+1))
    k = np.argmax(sizes) + 1
    if near is not None and n > 1:
        P = np.atleast_2d(np.asarray(near, float))
        P = P[np.isfinite(P).all(1)]
        if len(P):
            px = np.clip(np.round(P[:, 0]).astype(int), 0, m.shape[1] - 1)
            py = np.clip(np.round(P[:, 1]).astype(int), 0, m.shape[0] - 1)
            hit = lab[py, px]
            if not (hit > 0).any():          # nothing right under the points: nearest object
                idx = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
                d = np.hypot(idx[0][py, px] - py, idx[1][py, px] - px)
                hit = np.where(d < 40, lab[idx[0][py, px], idx[1][py, px]], 0)
            hit = hit[hit > 0]
            if len(hit):
                kk = int(np.bincount(hit).argmax())
                if sizes[kk-1] >= min_area:
                    k = kk
    if sizes[k-1] < min_area:
        return np.zeros_like(m), a
    m = lab == k
    m = ndi.binary_closing(m, iterations=2)
    return m, a

def skeleton_graph_info(mask):
    sk = skeletonize(mask)
    nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
    ends = np.argwhere(sk & (nb == 1))
    branches = np.argwhere(sk & (nb >= 3))
    lab, nholes = ndi.label(~mask)
    return sk, ends, branches, nholes - 1
