"""Train YOLO11n-seg on dataset_zoom (original + offline zoom-in crops) with strong
scale augmentation, and log the competition-style mean IoU / counting during training.

IoU metric (same rule as score.py): one-to-one matching of predicted and GT masks,
class ignored, per image sum(matched IoU) / max(n_GT, n_pred), averaged over images.
It is evaluated every EVAL_EVERY epochs on two sets:
  full = the 7 valid images, zoom = 28 zoomed crops of them.
Results go to runs/<name>/iou_log.csv and best_iou.pt is saved separately from best.pt.
"""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT = Path(__file__).parent
DATA = ROOT / "dataset_zoom"
NAME = "yolo11n-seg-zoom"
RUN = ROOT / "runs" / NAME
EVAL_EVERY = 5
EVAL_SIDE = 1024        # evaluate at this long side (the 4096x3072 originals are too heavy)
CONF = 0.05


def build_eval_set(img_dir, lbl_dir, cache):
    cache.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(Path(img_dir).glob("*.jpg")):
        img = cv2.imread(str(p))
        k = min(1.0, EVAL_SIDE / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        q = cache / f"{p.stem}.jpg"
        cv2.imwrite(str(q), img)
        gts = []
        for line in (Path(lbl_dir) / f"{p.stem}.txt").read_text().splitlines():
            v = line.split()
            if len(v) < 7:
                continue
            pts = (np.array(v[1:], float).reshape(-1, 2) * [W, H]).round().astype(np.int32)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            gts.append(m.astype(bool))
        items.append((str(q), gts))
    return items


def evaluate(weights, items, model_cache={}):
    model = YOLO(str(weights))
    ious, counts = [], []
    for path, gts in items:
        r = model.predict(path, imgsz=640, conf=CONF, retina_masks=True, verbose=False, device=0)[0]
        preds = [] if r.masks is None else (r.masks.data.cpu().numpy() > 0.5)
        n_g, n_p = len(gts), len(preds)
        if n_g == 0 and n_p == 0:
            ious.append(1.0); counts.append(1.0); continue
        if n_g == 0 or n_p == 0:
            ious.append(0.0); counts.append(0.0); continue
        G = np.stack(gts).reshape(n_g, -1).astype(np.float32)
        P = np.asarray(preds).reshape(n_p, -1).astype(np.float32)
        inter = G @ P.T
        iou = inter / np.maximum(G.sum(1)[:, None] + P.sum(1)[None] - inter, 1)
        rr, cc = linear_sum_assignment(-iou)
        ious.append(sum(iou[a, b] for a, b in zip(rr, cc)) / max(n_g, n_p))
        counts.append(sum(1 for a, b in zip(rr, cc) if iou[a, b] > 0) / max(n_g, n_p))
    return float(np.mean(ious)), float(np.mean(counts))


def main():
    cache = ROOT / "runs" / "_iou_cache"
    sets = {
        "full": build_eval_set(DATA / "valid" / "images", DATA / "valid" / "labels", cache / "full"),
        "zoom": build_eval_set(DATA / "valid_zoom" / "images", DATA / "valid_zoom" / "labels", cache / "zoom"),
    }
    best = {"score": -1.0}
    log_path = RUN / "iou_log.csv"

    def on_epoch_end(trainer):
        ep = trainer.epoch + 1
        if ep % EVAL_EVERY and ep != trainer.epochs:
            return
        last = Path(trainer.last)
        row = {"epoch": ep}
        for k, items in sets.items():
            row[f"{k}_iou"], row[f"{k}_count"] = evaluate(last, items)
        score = (row["full_iou"] + row["zoom_iou"]) / 2
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        flag = ""
        if score > best["score"]:
            best["score"] = score
            shutil.copy2(last, RUN / "weights" / "best_iou.pt")
            flag = "  <- best_iou.pt"
        print(f"[IoU] epoch {ep}: full IoU {row['full_iou']:.3f} count {row['full_count']:.3f} | "
              f"zoom IoU {row['zoom_iou']:.3f} count {row['zoom_count']:.3f}{flag}", flush=True)

    model = YOLO("yolo11n-seg.pt")
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(
        data=str(DATA / "data.yaml"),
        epochs=120,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        seed=42,
        # --- data augmentation (train split only) ---
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=180,
        translate=0.1, scale=0.9, shear=2.0,   # scale 0.9 -> random zoom 0.1x .. 1.9x
        flipud=0.5, fliplr=0.5,
        mosaic=1.0, close_mosaic=15,
        mixup=0.1, copy_paste=0.3,
        project=str(ROOT / "runs"),
        name=NAME,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
