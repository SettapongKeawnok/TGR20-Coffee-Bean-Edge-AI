"""Stage 2 of Day 3: per-bean colour / shape / texture features + a logistic-regression
classifier stored as plain numpy arrays (no scikit-learn needed at inference).

Features (92 dims), computed on a 224x224 square crop of each bean whose background is
set to white, after white-balancing the photo against its white background:
  colour  : Lab + HSV mean / std / 10-50-90 percentiles inside the bean, a*b* histogram
  shape   : aspect ratio, solidity, circularity, deepest notch (smoothed contour)
  texture : uniform LBP histograms (r=1, 3), gradient magnitude mean / std
"""
import cv2
import numpy as np

SIDE = 224
PAD = 0.1


def local_binary_pattern(g, P, R, method="uniform"):
    """Uniform LBP in plain numpy (same result as skimage.feature.local_binary_pattern
    for method="uniform"; skimage is not needed, which keeps the Pi install light)."""
    g = g.astype(np.float64)
    H, W = g.shape
    pad = R + 2
    gp = np.pad(g, pad)
    th = 2 * np.pi * np.arange(P) / P
    rr, cc = np.round(-R * np.sin(th), 5), np.round(R * np.cos(th), 5)
    bits = []
    for i in range(P):
        r0, c0 = int(np.floor(rr[i])), int(np.floor(cc[i]))
        dr, dc = rr[i] - r0, cc[i] - c0

        def sh(a, b):
            return gp[pad + r0 + a:pad + r0 + a + H, pad + c0 + b:pad + c0 + b + W]
        top = (1 - dc) * sh(0, 0) + dc * sh(0, 1)
        bot = (1 - dc) * sh(1, 0) + dc * sh(1, 1)
        bits.append(((1 - dr) * top + dr * bot - g) >= 0)
    bits = np.stack(bits)
    changes = (bits[:-1] != bits[1:]).sum(0)
    return np.where(changes <= 2, bits.sum(0), P + 1)


def wb_gain(img, bean_mask):
    """Per-channel gain so the median white background becomes 235."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sm = cv2.resize(bean_mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    bg = cv2.dilate(sm, np.ones((9, 9), np.uint8)) == 0
    ref = np.median(small[bg], axis=0) if bg.sum() > 100 else np.percentile(small.reshape(-1, 3), 90, axis=0)
    return (235.0 / np.maximum(ref, 1)).astype(np.float32)


def bean_crop(img, gain, label, oid, pts):
    """Square crop around one bean (white-balanced, background -> white) and its mask."""
    x, y, w, h = cv2.boundingRect(pts)
    s = int(max(w, h) * (1 + 2 * PAD))
    x0, y0 = int(x + w / 2 - s / 2), int(y + h / 2 - s / 2)
    H, W = img.shape[:2]
    c = np.full((s, s, 3), 255, np.uint8)
    m = np.zeros((s, s), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    part = img[sy0:sy1, sx0:sx1].astype(np.float32) * gain
    c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.clip(part, 0, 255).astype(np.uint8)
    m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = (label[sy0:sy1, sx0:sx1] == oid)
    c = cv2.resize(c, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
    c[m == 0] = 255
    return c, m


def features(crop, m):
    f = []
    sel = m > 0
    if sel.sum() < 10:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[sel]
    for px in (lab, cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[sel]):
        px = px.astype(np.float32)
        f += list(px.mean(0)) + list(px.std(0))
        f += list(np.percentile(px, [10, 50, 90], axis=0).ravel())
    h2, _, _ = np.histogram2d(lab[:, 1], lab[:, 2], bins=6, range=[[100, 180], [100, 200]])
    f += list((h2 / sel.sum()).ravel())
    sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2) > 0.5
    cs, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    cnt = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True)
    area = cv2.contourArea(cnt)
    per = cv2.arcLength(cnt, True)
    hull = cv2.convexHull(cnt)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    depth = 0.0
    try:
        d = cv2.convexityDefects(cnt, cv2.convexHull(cnt, returnPoints=False))
        if d is not None:
            # OpenCV versions return (N, 1, 4) or (N, 4): reshape so both work
            depth = np.asarray(d).reshape(-1, 4)[:, 3].max() / 256 / max(np.sqrt(area), 1)
    except cv2.error:
        pass
    f += [min(rw, rh) / max(rw, rh, 1), area / max(cv2.contourArea(hull), 1),
          4 * np.pi * area / max(per * per, 1), depth]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    for r in (1, 3):
        lbp = local_binary_pattern(g, 8, r, "uniform")[sel]
        f += list(np.bincount(lbp.astype(int), minlength=10)[:10] / sel.sum())
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)[cv2.erode(m, np.ones((7, 7), np.uint8)) > 0]
    f += [mag.mean() if mag.size else 0, mag.std() if mag.size else 0]
    return np.array(f, np.float32)


def image_features(img, label, objects):
    """Features for every object of one image (None where a bean is too small)."""
    gain = wb_gain(img, (label > 0).astype(np.uint8))
    out = []
    nt = cv2.getNumThreads()
    cv2.setNumThreads(1)          # tiny crops: thread start-up costs more than it saves
    try:
        for o in objects:
            pts = np.array(o["polygon"], np.int32)
            crop, m = bean_crop(img, gain, label, o["id"], pts)
            out.append(features(crop, m))
    finally:
        cv2.setNumThreads(nt)
    return out


class BeanClassifier:
    """Multinomial logistic regression saved by train_bean_cls.py."""

    def __init__(self, path):
        z = np.load(path)
        self.mean, self.scale, self.coef, self.bias = z["mean"], z["scale"], z["coef"], z["bias"]

    def proba(self, f):
        x = (f - self.mean) / self.scale
        z = self.coef @ x + self.bias
        e = np.exp(z - z.max())
        return e / e.sum()
