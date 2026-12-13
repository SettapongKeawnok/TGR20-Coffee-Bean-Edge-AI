"""Offline zoom-in augmentation for YOLO-seg: crop a region (zoom 1.5x-4x) around
a bean, rescale, and clip the polygons. Usage:
python make_zoom_aug.py <src_dir with images/ labels/> <dst_dir> [crops_per_zoom]
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ZOOMS = (1.5, 2.0, 3.0, 4.0)
OUT_SIDE = 1280      # long side of saved crops
MIN_VISIBLE = 0.5    # keep a bean only if >=50% of it is inside the crop
MIN_PIX = 150        # ... and it has at least this many pixels


def read_labels(path, W, H):
    objs = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 7:
            objs.append((int(v[0]), np.array(v[1:], float).reshape(-1, 2) * [W, H]))
    return objs


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    rng = random.Random(0)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    total = 0
    for ip in sorted((src / "images").glob("*.jpg")):
        img = cv2.imread(str(ip))
        H, W = img.shape[:2]
        objs = read_labels(src / "labels" / (ip.stem + ".txt"), W, H)
        if not objs:
            continue
        for z in ZOOMS:
            for k in range(n_per):
                cw, ch = int(W / z), int(H / z)
                for _ in range(30):
                    _, poly = rng.choice(objs)
                    cx, cy = poly.mean(0) + [rng.uniform(-.3, .3) * cw, rng.uniform(-.3, .3) * ch]
                    x0 = int(np.clip(cx - cw / 2, 0, W - cw)); y0 = int(np.clip(cy - ch / 2, 0, H - ch))
                    s = OUT_SIDE / max(cw, ch)
                    ow, oh = max(int(cw * s), 1), max(int(ch * s), 1)
                    lines = []
                    for c, p in objs:
                        q = (p - [x0, y0]) * s
                        full = abs(cv2.contourArea(q.astype(np.float32)))
                        m = np.zeros((oh, ow), np.uint8)
                        cv2.fillPoly(m, [q.round().astype(np.int32)], 1)
                        vis = int(m.sum())
                        if vis < MIN_PIX or vis < MIN_VISIBLE * max(full, 1):
                            continue
                        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
                        if len(cnt) < 3:
                            continue
                        n = cnt / [ow, oh]
                        lines.append(f"{c} " + " ".join(f"{a:.6f}" for a in n.ravel()))
                    if lines:
                        break
                else:
                    continue
                name = f"{ip.stem[:40]}_z{z}_{k}"
                crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (ow, oh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst / "images" / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (dst / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
                total += 1
    print(f"{total} zoom crops -> {dst}")


if __name__ == "__main__":
    main()
