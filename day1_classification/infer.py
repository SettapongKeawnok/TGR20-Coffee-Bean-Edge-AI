import argparse
import csv
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps

# ลำดับคลาสตาม Label Encoding ของโมเดล coffee_rf.joblib (0 ถึง 6)
MODEL_CLASSES: List[str] = [
    "black",
    "broken",
    "good",
    "husk",
    "immature",
    "parchment",
    "shell",
]

# รายชื่อคลาสที่อนุญาตตาม INFER_SPEC.md
VALID_CLASSES: List[str] = [
    "good",
    "shell",
    "black",
    "husk",
    "broken",
    "parchment",
    "immature",
]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_model(weights_path: Union[str, Path]):
    """โหลดโมเดล RandomForestClassifier จากโฟลเดอร์ weights/ หรือไฟล์ .joblib โดยตรง"""
    w_path = Path(weights_path)
    if not w_path.exists():
        raise FileNotFoundError(f"Weights path not found: {w_path}")

    model_file = None
    if w_path.is_file():
        model_file = w_path
    elif w_path.is_dir():
        preferred = w_path / "coffee_rf.joblib"
        if preferred.is_file():
            model_file = preferred
        else:
            candidates = sorted(
                list(w_path.glob("*.joblib")) + list(w_path.glob("*.pkl"))
            )
            if candidates:
                model_file = candidates[0]

    if model_file is None or not model_file.is_file():
        raise FileNotFoundError(
            f"No valid model file (.joblib/.pkl) found in: {w_path}"
        )

    try:
        model = joblib.load(model_file)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from {model_file}: {exc}") from exc

    # ตั้งค่า n_jobs = 1 เพื่อลด overhead ของการสร้าง thread บน Raspberry Pi 4 (CPU)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    return model


def read_image_with_exif(image_path: Union[str, Path]) -> np.ndarray:
    """อ่านไฟล์ภาพและหมุนภาพตามค่า EXIF Orientation ก่อนแปลงเป็น BGR สำหรับ OpenCV"""
    try:
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise RuntimeError(f"Cannot read image '{image_path}': {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError(f"Invalid image dimensions for '{image_path}'")

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _extract_single_contour_features(
    cnt: np.ndarray,
    lab: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
    bg_lab: np.ndarray,
) -> List[float]:
    """สกัดฟีเจอร์ 21 ตัวจากเมล็ดกาแฟ 1 เมล็ด"""
    x, y, w, h = cv2.boundingRect(cnt)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [cnt - [x, y]], -1, 255, -1)

    # Erode ขอบเล็กน้อยเพื่อตัดเงาและขอบกระดาษสีขาวออกจากการคำนวณค่าสี
    mask_er = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=2)
    if int((mask_er > 0).sum()) < 50:
        mask_er = mask

    px_lab = lab[y : y + h, x : x + w][mask_er > 0]
    px_hsv = hsv[y : y + h, x : x + w][mask_er > 0]

    L = px_lab[:, 0].astype(np.float64)
    A = px_lab[:, 1].astype(np.float64)
    B = px_lab[:, 2].astype(np.float64)

    H = px_hsv[:, 0].astype(np.float64)
    S = px_hsv[:, 1].astype(np.float64)
    V = px_hsv[:, 2].astype(np.float64)

    l_mean, a_mean, b_mean = float(L.mean()), float(A.mean()), float(B.mean())
    l_std, a_std, b_std = float(L.std()), float(A.std()), float(B.std())
    h_mean, s_mean, v_mean = float(H.mean()), float(S.mean()), float(V.mean())

    # ค่าสีสัมพัทธ์เทียบกับพื้นหลังกระดาษ
    dl_bg = l_mean - float(bg_lab[0])
    da_bg = a_mean - float(bg_lab[1])
    db_bg = b_mean - float(bg_lab[2])

    # เปอร์เซ็นไทล์ความสว่างและความอิ่มตัวของสี
    l_p10 = float(np.percentile(L, 10))
    l_p90 = float(np.percentile(L, 90))
    l_range = l_p90 - l_p10
    s_p90 = float(np.percentile(S, 90))

    # รูปทรงเรขาคณิตของเมล็ด
    cnt_smooth = cv2.approxPolyDP(cnt, 0.004 * cv2.arcLength(cnt, True), True)
    area = float(cv2.contourArea(cnt))
    peri = float(cv2.arcLength(cnt_smooth, True))
    circularity = min(0.95, float(4.0 * np.pi * area / (peri * peri + 1e-6)))

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / (hull_area + 1e-6))

    rect = cv2.minAreaRect(cnt)
    rw, rh = float(rect[1][0]), float(rect[1][1])
    aspect_ratio = float(max(rw, rh) / (min(rw, rh) + 1e-6))

    # ความขรุขระของพื้นผิว (Laplacian Variance) และสัดส่วนพื้นที่ว่างในกรอบหมุน
    lap = cv2.Laplacian(gray[y : y + h, x : x + w], cv2.CV_64F)
    lap_var = float(lap[mask_er > 0].var())
    box_deficit = float(1.0 - (area / (rw * rh + 1e-6)))

    return [
        l_mean,
        a_mean,
        b_mean,
        l_std,
        a_std,
        b_std,
        h_mean,
        s_mean,
        v_mean,
        dl_bg,
        da_bg,
        db_bg,
        l_p10,
        l_p90,
        l_range,
        s_p90,
        circularity,
        solidity,
        aspect_ratio,
        lap_var,
        box_deficit,
    ]


def extract_image_bean_features(bgr_img: np.ndarray) -> np.ndarray:
    """ทำการ Preprocessing แบบคงที่และสกัดฟีเจอร์ 21 ตัวของเมล็ดกาแฟในภาพ"""
    h0, w0 = bgr_img.shape[:2]
    max_dim = max(h0, w0)
    scale = 1024.0 / float(max_dim) if max_dim > 0 else 1.0
    new_w = max(64, int(round(w0 * scale)))
    new_h = max(64, int(round(h0 * scale)))
    img = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # ตัดขอบนอก 5% เพื่อป้องกันขอบโต๊ะหรือเงาขอบภาพรบกวน Otsu Threshold
    h_img, w_img = img.shape[:2]
    pad_y, pad_x = int(h_img * 0.05), int(w_img * 0.05)
    if h_img - 2 * pad_y >= 32 and w_img - 2 * pad_x >= 32:
        img = img[pad_y : h_img - pad_y, pad_x : w_img - pad_x]

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    diff = np.linalg.norm(lab.astype(np.float32) - bg_lab, axis=2)
    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)

    _, th = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(img.shape[0] * img.shape[1])
    min_area = max(50.0, img_area * 0.0003)
    max_area = img_area * 0.25

    beans = [c for c in cnts if min_area < cv2.contourArea(c) < max_area]

    # Fallback กรณีภาพถ่ายระยะใกล้หรือเมล็ดมีขนาดแตกต่างจากปกติ
    if not beans and cnts:
        valid_cnts = [c for c in cnts if cv2.contourArea(c) >= 25.0]
        if valid_cnts:
            beans = [max(valid_cnts, key=cv2.contourArea)]

    if not beans:
        # Fallback ใช้พื้นที่กลางภาพหากไม่พบ contour
        ch, cw = img.shape[:2]
        cnt_fallback = np.array(
            [
                [[cw // 4, ch // 4]],
                [[(3 * cw) // 4, ch // 4]],
                [[(3 * cw) // 4, (3 * ch) // 4]],
                [[cw // 4, (3 * ch) // 4]],
            ],
            dtype=np.int32,
        )
        beans = [cnt_fallback]

    # เรียงลำดับ contour ตามตำแหน่ง (y, x) เพื่อให้ผลลัพธ์คงที่เสมอ
    beans.sort(key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    features = [
        _extract_single_contour_features(cnt, lab, hsv, gray, bg_lab)
        for cnt in beans
    ]
    return np.asarray(features, dtype=np.float64)


def predict_image(model, image_input: Union[str, Path, np.ndarray]) -> str:
    """ทำนายคลาสของภาพ 1 ภาพ (คืนค่าเป็นชื่อคลาสตัวพิมพ์เล็ก 1 คลาส)"""
    if isinstance(image_input, (str, Path)):
        bgr_img = read_image_with_exif(image_input)
    elif isinstance(image_input, np.ndarray):
        bgr_img = image_input
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    X = extract_image_bean_features(bgr_img)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        avg_probs = np.sum(probs, axis=0)
        pred_idx = int(np.argmax(avg_probs))
    else:
        preds = model.predict(X)
        vals, counts = np.unique(preds, return_counts=True)
        pred_idx = int(vals[np.argmax(counts)])

    if isinstance(pred_idx, (int, np.integer)) and 0 <= pred_idx < len(MODEL_CLASSES):
        pred_class = MODEL_CLASSES[pred_idx]
    else:
        pred_class = str(pred_idx).strip().lower()

    if pred_class not in VALID_CLASSES:
        raise ValueError(f"Invalid predicted class '{pred_class}'")

    return pred_class


def collect_input_images(input_path: Path, out_path: Path) -> List[Path]:
    """รวบรวมไฟล์ภาพ .jpg, .jpeg, .png และเรียงลำดับตามชื่อไฟล์"""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.name}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"Invalid input path: {input_path}")

    # ค้นหาไฟล์ภาพในโฟลเดอร์ input โดยตรงก่อน
    direct_images = [
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if direct_images:
        images = direct_images
    else:
        # กรณีโฟลเดอร์ input มีโฟลเดอร์ย่อย (เช่น โฟลเดอร์แยกคลาส) ให้ค้นหาแบบ recursive
        out_resolved = out_path.resolve()
        images = []
        for p in input_path.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                p_resolved = p.resolve()
                if out_resolved in p_resolved.parents:
                    continue
            except Exception:
                pass
            if "weights" in p.parts or "outputs" in p.parts:
                continue
            images.append(p)

    if not images:
        raise FileNotFoundError(f"No valid images (.jpg, .jpeg, .png) found in: {input_path}")

    # เรียงลำดับตามชื่อไฟล์เพื่อให้ผลลัพธ์สม่ำเสมอ
    images.sort(key=lambda p: p.name)

    # ตรวจสอบว่าไม่มีชื่อไฟล์ซ้ำกันตามข้อกำหนด
    seen_names = set()
    for img_p in images:
        if img_p.name in seen_names:
            raise ValueError(f"Duplicate input filename detected: {img_p.name}")
        seen_names.add(img_p.name)

    return images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coffee Bean Defect Classification Inference — Day 1 (TGR-33)"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="โฟลเดอร์ภาพทดสอบ หรือไฟล์ภาพหนึ่งไฟล์",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="โฟลเดอร์ weights/ หรือไฟล์โมเดล",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="โฟลเดอร์บันทึกผลลัพธ์",
    )
    return parser.parse_args()


def main() -> int:
    try:
        args = parse_args()
        input_path = Path(args.input)
        weights_path = Path(args.weights)
        out_path = Path(args.out)

        if input_path.exists() and out_path.exists():
            if input_path.resolve() == out_path.resolve():
                raise ValueError("--out directory must be separate from --input")

        model = load_model(weights_path)
        image_files = collect_input_images(input_path, out_path)

        # สร้างโฟลเดอร์ผลลัพธ์และโฟลเดอร์ย่อยทั้ง 7 คลาส
        out_path.mkdir(parents=True, exist_ok=True)
        for cls_name in VALID_CLASSES:
            (out_path / cls_name).mkdir(parents=True, exist_ok=True)

        predictions: List[Tuple[str, str]] = []
        for img_path in image_files:
            pred_cls = predict_image(model, img_path)
            if pred_cls not in VALID_CLASSES:
                raise RuntimeError(
                    f"Prediction '{pred_cls}' for '{img_path.name}' is not in valid classes"
                )
            dest_file = out_path / pred_cls / img_path.name
            shutil.copy2(img_path, dest_file)
            predictions.append((img_path.name, pred_cls))

        if len(predictions) != len(image_files):
            raise RuntimeError("Mismatch between number of input images and predictions")

        csv_path = out_path / "predictions.csv"
        with open(csv_path, mode="w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["filename", "class"])
            for filename, cls_name in predictions:
                writer.writerow([filename, cls_name])

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
