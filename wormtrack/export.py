"""Overlay-video export. OpenCV's writer is picky, above all on macOS: it wants an absolute
path, fails silently with a codec the system lacks, and then leaves an empty file. So the
path is made absolute, several codecs are tried, and the result is checked."""
import os

import cv2
import numpy as np

from .wormseg import SCALE

HEAD_C, TAIL_C = (220, 40, 40), (30, 160, 60)          # RGB
CODECS = [('.mp4', 'mp4v'), ('.mp4', 'avc1'), ('.avi', 'MJPG')]


def open_writer(fn, fps, size):
    """Returns (writer, file name actually used). Raises IOError if no codec works."""
    fn = os.path.abspath(os.path.expanduser(fn))
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    base, ext = os.path.splitext(fn)
    order = sorted(CODECS, key=lambda c: c[0] != (ext.lower() or '.mp4'))   # asked-for container first
    for e, cc in order:
        out = base + e
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), float(fps), (int(size[0]), int(size[1])))
        if vw.isOpened():
            return vw, out
        vw.release()
        if os.path.exists(out) and os.path.getsize(out) == 0:
            os.remove(out)
    raise IOError(f'OpenCV could not open a video writer for {fn}')


def write_overlay(video, CL, fps, size, f0, f1, fn, progress=None):
    """Writes frames f0..f1-1 of the video, scaled to `size`, with the fitted line and the
    head (red) and tail (green) marked. Returns the file name written."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    vw, out = open_writer(fn, fps, size)
    n = 0
    try:
        for i in range(f0, f1):
            ok, f = cap.read()
            if not ok:
                break
            im = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            X = CL[i]
            if np.isfinite(X).all():
                p = (X / SCALE).astype(np.int32)
                cv2.polylines(im, [p], False, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.circle(im, (int(p[0][0]), int(p[0][1])), 4, HEAD_C[::-1], -1)
                cv2.circle(im, (int(p[-1][0]), int(p[-1][1])), 4, TAIL_C[::-1], -1)
            cv2.putText(im, f'{i}  {i / fps:7.2f}s', (8, 22), 0, 0.6, (255, 255, 255), 2)
            vw.write(im)
            n += 1
            if progress and (i - f0) % 50 == 0:
                progress(i - f0, f1 - f0)
    finally:
        vw.release()
        cap.release()
    if n == 0 or not os.path.exists(out) or os.path.getsize(out) < 1000:
        raise IOError(f'the overlay video {out} came out empty')
    return out
