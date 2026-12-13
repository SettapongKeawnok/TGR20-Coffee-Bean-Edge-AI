"""Day 3 inference (team_33): YOLO11n-seg (ONNX Runtime, CPU), optional stage-2 bean classifier.

python infer.py --input <test_folder/> --weights <weights_folder/> --out <output_folder/>

Writes  <out>/seg_mask/<image>.png   uint16, 0 = background, 1..N = bean N
        <out>/predictions.json       per image: image_name + objects [id, class, polygon]  (HTTP, page 6)
        <out>/mqtt/<image>.json      the JSON that is published on MQTT (class only, page 7)
        <out>/vis/<image>.jpg        overlay (skip with --no-vis)

Stage 1  YOLO11n-seg finds every bean (mask + polygon) and gives 7 class scores.
Stage 2  (optional, --w < 1) each bean is described by colour / shape / texture features
         (bean_cls.py) and a small logistic regression gives 7 class probabilities.
Final    class = argmax( W * seg_scores + (1 - W) * stage2_probs ).  Default W = 1.0 (seg only):
         the Day 3 score has no per-bean class accuracy term and stage 2 costs latency (25 % of Day 3).
Class names in the OUTPUT are lower-case (API_DOCS.md): black, broken, good, husk, immature, parchment, shell.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bean_cls import BeanClassifier, image_features  # noqa: E402

NAMES = ["black", "broken", "good", "husk", "immature", "parchment", "shell"]
EXTS = {".jpg", ".jpeg", ".png"}
CONF, NMS_IOU, MASK_THR, MIN_AREA = 0.40, 0.5, 0.5, 30   # scanned on 130 test images (n960): best IoU on clean photos
REL_MIN_AREA = 0.25               # drop pieces < 0.25 x median bean area (debris on noisy backgrounds; 0 = off)
FUSE_W = 1.0                      # 1.0 = seg model only; 0.5 turns stage 2 on (needs weights/bean_cls.npz)
# Output spelling: all lower-case, the same in predictions.json "class" and the MQTT "counts" keys
# (API_DOCS.md; the PDF page 7 writes "Parchment" but the announced API uses "parchment", like Day 2).
OUT_NAME = {n: n for n in NAMES}
COUNT_KEYS = ["good", "shell", "black", "husk", "broken", "parchment", "immature"]   # order of the API docs
# defect = every bean that is not "good" (same rule as the organisers' client_test.py: total - good)
DEFECT_CLASSES = {"black", "broken", "husk", "immature", "parchment", "shell"}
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


def input_hw(sess):
    """(height, width) of the model input; a rectangular model (e.g. 1280x960) is used for 4:3 photos."""
    s = sess.get_inputs()[0].shape
    return int(s[2]), int(s[3])


def letterbox(img, size):
    hi, wi = (size, size) if isinstance(size, int) else size
    h, w = img.shape[:2]
    r = min(hi / h, wi / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (hi - nh) // 2, (wi - nw) // 2
    canvas = np.full((hi, wi, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, r, left, top


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict(sess, img):
    """List of (seg class scores (7,), score, (x0, y0, roi bool mask)) sorted by score."""
    hi, wi = input_hw(sess)
    H, W = img.shape[:2]
    canvas, r, left, top = letterbox(img, (hi, wi))
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out, proto = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x)})
    pred = out[0].T                                # (N, 4+nc+32)
    nc = len(NAMES)
    scores_all = pred[:, 4:4 + nc]
    # class-agnostic objectness: sum of class scores
    conf = np.minimum(scores_all.sum(1), 1.0)
    keep = conf >= CONF
    pred, scores_all, conf = pred[keep], scores_all[keep], conf[keep]
    if len(pred) == 0:
        return []
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    idx = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), CONF, NMS_IOU)).reshape(-1)
    if len(idx) == 0:
        return []
    coef = pred[idx, 4 + nc:]
    nm, mh, mw = proto.shape[1:]
    proto = proto[0]
    sx, sy = wi // mw, hi // mh                  # prototype stride (4); integer for every model we export
    res = []
    for k, i in enumerate(idx):
        bx1 = int(np.clip((cx[i] - bw[i] / 2 - left) / r, 0, W))
        by1 = int(np.clip((cy[i] - bh[i] / 2 - top) / r, 0, H))
        bx2 = int(np.clip(np.ceil((cx[i] + bw[i] / 2 - left) / r), 0, W))
        by2 = int(np.clip(np.ceil((cy[i] + bh[i] / 2 - top) / r), 0, H))
        if bx2 - bx1 < 2 or by2 - by1 < 2:
            continue
        tx1, ty1 = int(bx1 * r + left), int(by1 * r + top)
        tx2, ty2 = max(int(np.ceil(bx2 * r + left)), tx1 + 1), max(int(np.ceil(by2 * r + top)), ty1 + 1)
        # mask only inside this bean's box (+1 prototype pixel so the bilinear upsample equals the full-image one):
        # cost grows with the box area, not with (number of beans x whole image) -> dense heaps stay fast
        px1, py1 = max(tx1 // sx - 1, 0), max(ty1 // sy - 1, 0)
        px2, py2 = min(-(-tx2 // sx) + 1, mw), min(-(-ty2 // sy) + 1, mh)
        crop = sigmoid(coef[k] @ proto[:, py1:py2, px1:px2].reshape(nm, -1)).reshape(py2 - py1, px2 - px1)
        up = cv2.resize(crop, ((px2 - px1) * sx, (py2 - py1) * sy), interpolation=cv2.INTER_LINEAR)
        m = up[ty1 - py1 * sy:ty2 - py1 * sy, tx1 - px1 * sx:tx2 - px1 * sx]
        roi = cv2.resize(m, (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_LINEAR) > MASK_THR
        s = scores_all[i]
        res.append((s / max(float(s.sum()), 1e-6), float(conf[i]), (bx1, by1, roi)))
    res.sort(key=lambda t: -t[1])
    return res


def finalize(instances, shape):
    """Resolve overlaps (higher score wins), one filled component per bean so the
    polygon describes exactly the mask. Objects carry the seg scores in "_seg"."""
    H, W = shape
    label = np.zeros((H, W), np.uint16)
    objects = []
    for seg, _, (x0, y0, m) in instances:
        h, w = m.shape
        occ = label[y0:y0 + h, x0:x0 + w] > 0
        m = m & ~occ
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        poly_mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(poly_mask, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
        poly_mask = (poly_mask > 0) & ~occ
        if poly_mask.sum() < MIN_AREA:
            continue
        cnts, _ = cv2.findContours(poly_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        if len(cnt) < 3:
            continue
        final = np.zeros((h, w), np.uint8)
        cv2.drawContours(final, [cnt], -1, 1, thickness=cv2.FILLED)
        final = (final > 0) & ~occ
        oid = len(objects) + 1
        label[y0:y0 + h, x0:x0 + w][final] = oid
        pts = cnt.reshape(-1, 2) + np.array([x0, y0])
        objects.append({"id": oid, "class": NAMES[int(seg.argmax())], "polygon": pts.tolist(), "_seg": seg})
    return drop_small(label, objects)


def drop_small(label, objects):
    """Remove pieces smaller than REL_MIN_AREA x the median bean area of the image (debris / texture on noisy
    backgrounds); ids are renumbered 1..N so seg_mask and predictions.json stay identical. Only with >= 5 beans."""
    if REL_MIN_AREA <= 0 or len(objects) < 5:
        return label, objects
    areas = [cv2.contourArea(np.array(o["polygon"], np.int32).reshape(-1, 1, 2)) for o in objects]
    lim = REL_MIN_AREA * float(np.median(areas))
    if min(areas) >= lim:
        return label, objects
    keep = []
    for o, a in zip(objects, areas):
        pts = np.array(o["polygon"])
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0) + 1
        roi = label[y0:y1, x0:x1]
        if a < lim:
            roi[roi == o["id"]] = 0
            continue
        new = len(keep) + 1
        if new != o["id"]:
            roi[roi == o["id"]] = new
            o["id"] = new
        keep.append(o)
    return label, keep


def classify(img, label, objects, clf, w):
    """Stage 2 + fusion; sets each object's final class and removes "_seg"."""
    feats = [None] * len(objects)
    if clf is not None and w < 1.0:
        try:
            feats = image_features(img, label, objects)
        except Exception as e:      # stage 2 must never stop the run: fall back to seg classes
            print(f"WARNING: stage-2 classifier failed ({type(e).__name__}: {e}); using seg classes",
                  file=sys.stderr)
    for o, f in zip(objects, feats):
        p = o.pop("_seg")
        if f is not None:
            p = w * p + (1 - w) * clf.proba(f)
        o["class"] = NAMES[int(p.argmax())]
    return objects


def load_models(wdir, w):
    """(onnx session, stage-2 classifier or None). Stage 2 is loaded only when w < 1."""
    sess = load_session(wdir)
    clf = None
    if w < 1.0:
        if not (wdir / "bean_cls.npz").exists():
            fail(f"no bean_cls.npz in {wdir} (or run with --w 1.0)")
        clf = BeanClassifier(wdir / "bean_cls.npz")
    return sess, clf


def analyse(sess, clf, w, img):
    """One image -> (label map uint16, objects with class names in the internal (lower-case) spelling).
    A rectangular model is portrait or landscape; an image of the other orientation is turned 90 degrees
    for the model and the mask / polygons are turned back (exact, pixel for pixel)."""
    hi, wi = input_hw(sess)
    H, W = img.shape[:2]
    if hi != wi and H != W and (H > W) != (hi > wi):
        rimg = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)          # (x, y) -> (H-1-y, x)
        label, objects = finalize(predict(sess, rimg), rimg.shape[:2])
        objects = classify(rimg, label, objects, clf, w)
        label = cv2.rotate(label, cv2.ROTATE_90_COUNTERCLOCKWISE)
        for o in objects:
            o["polygon"] = [[int(y), int(H - 1 - x)] for x, y in o["polygon"]]
        return label, objects
    label, objects = finalize(predict(sess, img), img.shape[:2])
    return label, classify(img, label, objects, clf, w)


def out_objects(objects):
    """Objects as written to predictions.json (Day 3 class spelling)."""
    return [{"id": o["id"], "class": OUT_NAME[o["class"]], "polygon": o["polygon"]} for o in objects]


def mqtt_message(image_name, objects, latency_ms):
    """The JSON published on MQTT for one image (PDF page 7); counts agree with predictions.json."""
    counts = {k: 0 for k in COUNT_KEYS}
    for o in objects:
        counts[OUT_NAME[o["class"]]] += 1
    total = sum(counts.values())
    bad = sum(counts[k] for k in DEFECT_CLASSES)
    return {"image": image_name, "latency_ms": int(round(latency_ms)), "counts": counts,
            "defect_ratio": round(bad / total, 4) if total else 0.0}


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
        x, y = pts[:, 0].min(0)
        cv2.putText(vis, o["class"][:5], (int(x), max(int(y) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(vis, o["class"][:5], (int(x), max(int(y) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=float, default=FUSE_W, help="weight of the seg class scores (1.0 = seg only)")
    ap.add_argument("--no-vis", action="store_true")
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
    if len(set(stems)) != len(stems):
        fail("duplicate image names/stems in input")
    if out.resolve() == inp.resolve():
        fail("--out must be different from --input")
    sess, clf = load_models(wdir, a.w)
    (out / "seg_mask").mkdir(parents=True, exist_ok=True)
    (out / "mqtt").mkdir(parents=True, exist_ok=True)
    if not a.no_vis:
        (out / "vis").mkdir(parents=True, exist_ok=True)

    results, times, times_all = [], [], []
    sess.run(None, {sess.get_inputs()[0].name: np.zeros(sess.get_inputs()[0].shape, np.float32)})  # warm-up
    for p in images:
        t0 = time.perf_counter()
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            fail(f"cannot read image: {p}")
        label, objects = analyse(sess, clf, a.w, img)
        # latency_ms = read/decode + model + polygons (same definition as client.py); writing files is not included
        times.append(time.perf_counter() - t0)
        if not cv2.imwrite(str(out / "seg_mask" / f"{p.stem}.png"), label, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            fail(f"cannot write mask for {p.name}")
        times_all.append(time.perf_counter() - t0)
        msg = mqtt_message(p.name, objects, times[-1] * 1000)
        with open(out / "mqtt" / f"{p.stem}.json", "w", encoding="utf-8") as f:
            json.dump(msg, f, ensure_ascii=False)
        results.append({"image_name": p.name, "objects": out_objects(objects)})
        if not a.no_vis:
            cv2.imwrite(str(out / "vis" / f"{p.stem}.jpg"), overlay(img, label, objects))
        print(f"{p.name}: {len(objects)} grains {msg['counts']}, {times[-1]:.2f} s")
    with open(out / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"median {float(np.median(times)):.2f} s/image = latency_ms (read + inference + polygons) | "
          f"{float(np.median(times_all)):.2f} s/image incl. writing the seg_mask PNG (vis excluded)")


if __name__ == "__main__":
    main()
