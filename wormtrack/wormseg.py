import cv2, numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SCALE = 4  # work at 1/4 resolution

def make_background(samples_gray):
    bg = np.percentile(samples_gray, 98, axis=0).astype(np.uint8)
    return np.maximum(bg, cv2.medianBlur(bg, 31)).astype(np.float32)

def dish_roi(bg):
    """Circular ROI inside the dish rim (Hough on the background)."""
    g = cv2.GaussianBlur(bg.astype(np.uint8), (5, 5), 0)
    h, w = g.shape
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 1000, param1=60, param2=40,
                         minRadius=int(0.3*h), maxRadius=int(0.55*h))
    if c is None:
        cx, cy, r = w/2, h/2, 0.4*h
    else:
        cx, cy, r = c[0, 0]
    yy, xx = np.mgrid[:h, :w]
    return ((xx-cx)**2 + (yy-cy)**2) < (0.88*r)**2, (cx, cy, r)

def absorbance(gray, bg):
    return np.log((bg + 1.0) / (gray.astype(np.float32) + 1.0))

def segment(gray, bg, roi, thr=0.25, min_area=300):
    a = absorbance(cv2.GaussianBlur(gray, (3, 3), 0), bg)
    m = (a > thr) & roi
    m = ndi.binary_opening(m, iterations=1)
    lab, n = ndi.label(m)
    if n == 0:
        return np.zeros_like(m), a
    sizes = ndi.sum(m, lab, range(1, n+1))
    k = np.argmax(sizes) + 1
    if sizes[k-1] < min_area:
        return np.zeros_like(m), a
    m = ndi.binary_fill_holes(lab == k) if False else (lab == k)
    m = ndi.binary_closing(m, iterations=2)
    return m, a

def skeleton_graph_info(mask):
    sk = skeletonize(mask)
    nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
    ends = np.argwhere(sk & (nb == 1))
    branches = np.argwhere(sk & (nb >= 3))
    lab, nholes = ndi.label(~mask)
    return sk, ends, branches, nholes - 1
