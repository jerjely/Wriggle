"""A synthetic worm video with known ground truth: a dark, patterned worm that bends, coils,
sweeps its head and changes length in a lit dish. Nothing in it comes from a real recording.
Used by the self-test (python -m wormtrack --selftest) and for the screenshots in the README.

    python -m wormtrack.demo demo_worm.avi            # 900 frames, about 1.5 minutes to write
"""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

M = 200                                     # centreline points of the ground truth


def _noise(t, period, seed, n=4):
    r = np.random.default_rng(seed)
    y = np.zeros(len(t))
    for _ in range(n):
        y += r.normal() * np.sin(2 * np.pi * t / (period * r.uniform(0.6, 1.6)) + r.uniform(0, 6.3))
    return y / np.sqrt(n)


def make_demo_video(path, n_frames=900, fps=5.0, speed=1.0, travel=0.0, seed=7, progress=None):
    """Writes the video (2592 x 1944, like the lab camera) and returns (file name, truth), where
    truth is the true centreline, (frames, 200, 2) in full-resolution pixels, head first.
    speed: how much of the 30-second 'story' passes per 30 frames; travel: how far (in dish
    radii) the worm crawls across the dish during the clip."""
    rng = np.random.default_rng(seed)
    W, H = 1296, 972                         # drawn at half size, written at full size
    L0, R0 = 520.0, 17.0                     # body length and half width (half-size px)
    N = int(n_frames)
    t = np.arange(N) / 30.0 * speed
    s = np.linspace(0, 1, M)
    Lt = L0 * (1 + 0.05 * np.sin(2 * np.pi * t / 6.5) + 0.02 * _noise(t, 9, 1))
    coil = 0.9 + 2.6 * np.exp(-((t - 19) / 4.5) ** 2) + 0.5 * _noise(t, 11, 2)   # slow overall bend
    headk = 1.0 * _noise(t, 2.6, 3) + 0.3 * _noise(t, 1.2, 4)                    # head sweeps
    tailk = 0.5 * _noise(t, 3.0, 5)
    theta0 = 0.6 + 0.5 * _noise(t, 14, 6) + 0.25 * t / 30
    u = np.linspace(-0.5, 0.5, N) * travel * 0.445 * H
    cx = W / 2 + 70 * _noise(t, 18, 8) + 40 * np.sin(2 * np.pi * t / 30) + u
    cy = H / 2 - 10 + 60 * _noise(t, 20, 9) + 0.35 * u

    # food in the gut: fixed along the body, denser towards the back
    gut = gaussian_filter1d(rng.random(M), 2.0)
    gut = (gut - gut.min()) / np.ptp(gut)
    gut = 0.25 + 0.75 * gut * np.clip((s - 0.12) / 0.2, 0, 1) * np.clip((0.97 - s) / 0.06, 0, 1)
    prof = np.clip(np.minimum(s / 0.05, (1 - s) / 0.08), 0, 1) ** 0.5            # blunt head, pointed tail
    prof *= 1 + 0.12 * np.exp(-((s - 0.3) / 0.05) ** 2)

    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dc, dr = (W / 2 + 6, H / 2 - 8), 0.445 * H
    rr = np.hypot(xx - dc[0], yy - dc[1])
    bg = 168 - 22 * ((xx - 0.4 * W) ** 2 + (yy - 0.35 * H) ** 2) / (W * W)       # uneven light
    bg -= 55 * np.exp(-((rr - dr) / 5.0) ** 2) + 30 * np.exp(-((rr - dr * 1.07) / 4.0) ** 2)   # dish rim
    bg -= 9 * (rr > dr * 1.07)
    bg -= 60 * np.clip((yy - 0.83 * H - 0.08 * xx) / 60, 0, 1) * (rr > dr * 1.07)
    for _ in range(7):                                                           # bubbles and specks
        a, d = rng.uniform(0, 6.3), rng.uniform(0.6, 0.93) * dr
        cv2.circle(bg, (int(dc[0] + d * np.cos(a)), int(dc[1] + d * np.sin(a))), int(rng.integers(3, 6)),
                   float(120), 1, cv2.LINE_AA)
    bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 1.2)

    # OpenCV's writer wants an absolute path; Motion-JPEG in AVI needs no system codec
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = None
    for ext, cc in (('.avi', 'MJPG'), ('.mp4', 'mp4v'), ('.mp4', 'avc1')):
        out = os.path.splitext(path)[0] + ext
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), float(fps), (2 * W, 2 * H))
        if vw.isOpened():
            break
        vw.release()
        vw = None
    if vw is None:
        raise IOError('OpenCV could not open a video writer (tried MJPG, mp4v, avc1)')

    truth = np.zeros((N, M, 2), np.float32)
    for i in range(N):
        L = Lt[i]
        k = (coil[i] * (0.6 + 0.8 * s) + 0.77 * np.sin(2 * np.pi * (1.3 * s - 0.2 * t[i]))
             + headk[i] * 9 * np.exp(-s / 0.11) + tailk[i] * 6 * np.exp(-(1 - s) / 0.1))
        th = theta0[i] + np.cumsum(k) / M
        P = np.cumsum(np.c_[np.cos(th), np.sin(th)], 0) * L / M
        P = P - P.mean(0) + (cx[i], cy[i])
        truth[i] = 2 * P
        R = R0 * np.sqrt(L0 / L) * prof
        body = np.zeros((H, W), np.float32)
        food = np.zeros((H, W), np.float32)
        for j in range(M - 1):
            a = (int(round(P[j, 0] * 8)), int(round(P[j, 1] * 8)))
            b = (int(round(P[j + 1, 0] * 8)), int(round(P[j + 1, 1] * 8)))
            cv2.line(body, a, b, 1.0, max(1, int(round(2 * R[j]))), cv2.LINE_AA, 3)
            cv2.line(food, a, b, float(gut[j]), max(1, int(round(1.15 * R[j]))), cv2.LINE_AA, 3)
        A = 0.55 * cv2.GaussianBlur(body, (0, 0), 2.0) + 1.5 * cv2.GaussianBlur(food, (0, 0), 3.0)
        g = bg * np.exp(-A) + rng.normal(0, 1.6, (H, W))
        img = np.stack([g * 1.33 + 8, g, g * 1.36 + 10], -1)                     # magenta light (B, G, R)
        vw.write(cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (2 * W, 2 * H), interpolation=cv2.INTER_LINEAR))
        if progress and i % 10 == 0:
            progress(i, N)
    vw.release()
    if not os.path.exists(out) or os.path.getsize(out) < 10000:
        raise IOError(f'the video {out} came out empty')
    return out, truth


if __name__ == '__main__':
    fn = sys.argv[1] if len(sys.argv) > 1 else 'demo_worm.avi'
    out, truth = make_demo_video(fn, progress=lambda i, n: print(f'\r{i}/{n}', end='', flush=True))
    np.save(os.path.splitext(out)[0] + '_truth.npy', truth)
    print('\nwrote', out)
