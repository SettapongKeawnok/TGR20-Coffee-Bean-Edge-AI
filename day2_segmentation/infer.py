"""Day 2 inference: YOLO11n-seg (ONNX Runtime, CPU only, no PyTorch).

python infer.py --input test/ --weights weights/ --out outputs/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

NAMES = ["black", "broken", "good", "husk", "immature", "parchment", "shell"]
EXTS = {".jpg", ".jpeg", ".png"}
CONF, NMS_IOU, MASK_THR, MIN_AREA = 0.25, 0.6, 0.5, 30
COLORS = [(0, 0, 0), (0, 0, 255), (0, 200, 0), (255, 128, 0), (0, 200, 255), (255, 0, 255), (128, 128, 128)]


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def load_session(weights_dir):
    files = sorted(weights_dir.glob("*.onnx"))
    if not files:
        fail(f"no .onnx model in {weights_dir}")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(files[0]), so, providers=["CPUExecutionProvider"])


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, r, left, top


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict(sess, img):
    """Return list of (class_id, score, full-size bool mask) sorted by score desc."""
    size = sess.get_inputs()[0].shape[2]
    H, W = img.shape[:2]
    canvas, r, left, top = letterbox(img, size)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out, proto = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x)})
    pred = out[0].T                                # (N, 4+nc+32)
    nc = len(NAMES)
    scores_all = pred[:, 4:4 + nc]
    cls = scores_all.argmax(1)
    # class-agnostic objectness: sum of class scores (class is not scored, and an
    # uncertain class split would otherwise push every single score below threshold)
    conf = np.minimum(scores_all.sum(1), 1.0)
    keep = conf >= CONF
    pred, cls, conf = pred[keep], cls[keep], conf[keep]
    if len(pred) == 0:
        return []
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), CONF, NMS_IOU)  # class-agnostic
    idx = np.array(idx).reshape(-1)
    if len(idx) == 0:
        return []
    coef = pred[idx, 4 + nc:]
    mh, mw = proto.shape[2:]
    masks = sigmoid(coef @ proto[0].reshape(proto.shape[1], -1)).reshape(-1, mh, mw)
    res = []
    for k, i in enumerate(idx):
        # box in original-image coordinates
        bx1 = int(np.clip((cx[i] - bw[i] / 2 - left) / r, 0, W))
        by1 = int(np.clip((cy[i] - bh[i] / 2 - top) / r, 0, H))
        bx2 = int(np.clip(np.ceil((cx[i] + bw[i] / 2 - left) / r), 0, W))
        by2 = int(np.clip(np.ceil((cy[i] + bh[i] / 2 - top) / r), 0, H))
        if bx2 - bx1 < 2 or by2 - by1 < 2:
            continue
        # proto logits -> letterbox size, then crop+resize only the box region
        m = cv2.resize(masks[k], (size, size), interpolation=cv2.INTER_LINEAR)
        tx1, ty1 = int(bx1 * r + left), int(by1 * r + top)
        tx2, ty2 = max(int(np.ceil(bx2 * r + left)), tx1 + 1), max(int(np.ceil(by2 * r + top)), ty1 + 1)
        roi = cv2.resize(m[ty1:ty2, tx1:tx2], (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_LINEAR) > MASK_THR
        res.append((int(cls[i]), float(conf[i]), (bx1, by1, roi)))
    res.sort(key=lambda t: -t[1])
    return res


def finalize(instances, shape):
    """Resolve overlaps, keep one filled component per grain so mask == polygon."""
    H, W = shape
    label = np.zeros((H, W), np.uint16)
    objects = []
    for c, _, (x0, y0, m) in instances:
        h, w = m.shape
        occ = label[y0:y0 + h, x0:x0 + w] > 0
        m = m & ~occ
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        poly_mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(poly_mask, [cnt], -1, 1, thickness=cv2.FILLED)
        poly_mask = (poly_mask > 0) & ~occ
        if poly_mask.sum() < MIN_AREA:
            continue
        # re-extract so the polygon describes exactly the final mask
        cnts, _ = cv2.findContours(poly_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        if len(cnt) < 3:
            continue
        final = np.zeros((h, w), np.uint8)
        cv2.drawContours(final, [cnt], -1, 1, thickness=cv2.FILLED)
        final = (final > 0) & ~occ
        oid = len(objects) + 1
        view = label[y0:y0 + h, x0:x0 + w]
        view[final] = oid
        pts = cnt.reshape(-1, 2) + np.array([x0, y0])
        objects.append({"id": oid, "class": NAMES[c], "polygon": pts.tolist()})
    return label, objects


def overlay(img, label, objects, max_side=1024):
    H, W = img.shape[:2]
    k = min(1.0, max_side / max(H, W))
    sz = (max(int(W * k), 1), max(int(H * k), 1))
    vis = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
    lab = cv2.resize(label, sz, interpolation=cv2.INTER_NEAREST)
    col = np.zeros_like(vis)
    for o in objects:
        col[lab == o["id"]] = COLORS[NAMES.index(o["class"])]
    sel = lab > 0
    vis[sel] = (0.55 * vis[sel] + 0.45 * col[sel]).astype(np.uint8)
    for o in objects:
        pts = (np.array(o["polygon"], np.float32) * k).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (255, 255, 255), 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inp, wdir, out = Path(a.input), Path(a.weights), Path(a.out)
    if not inp.is_dir():
        fail(f"input folder not found: {inp}")
    if not wdir.is_dir():
        fail(f"weights folder not found: {wdir}")
    images = sorted((p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in EXTS), key=lambda p: p.name)
    if not images:
        fail(f"no images in {inp}")
    stems = [p.stem for p in images]
    if len(set(stems)) != len(stems) or len({p.name for p in images}) != len(images):
        fail("duplicate image names/stems in input")
    if out.resolve() == inp.resolve():
        fail("--out must be different from --input")
    sess = load_session(wdir)
    (out / "seg_mask").mkdir(parents=True, exist_ok=True)
    (out / "vis").mkdir(parents=True, exist_ok=True)

    results, times = [], []
    sess.run(None, {sess.get_inputs()[0].name: np.zeros(sess.get_inputs()[0].shape, np.float32)})  # warm-up
    for p in images:
        t0 = time.perf_counter()
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # applies EXIF orientation
        if img is None:
            fail(f"cannot read image: {p}")
        label, objects = finalize(predict(sess, img), img.shape[:2])
        if not cv2.imwrite(str(out / "seg_mask" / f"{p.stem}.png"), label, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            fail(f"cannot write mask for {p.name}")
        cv2.imwrite(str(out / "vis" / f"{p.stem}.jpg"), overlay(img, label, objects))
        results.append({"image_name": p.name, "objects": objects})
        times.append(time.perf_counter() - t0)
        print(f"{p.name}: {len(objects)} grains, {times[-1]:.2f} s")
    with open(out / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"median {float(np.median(times)):.2f} s/image (includes vis + file writing)")


if __name__ == "__main__":
    main()
