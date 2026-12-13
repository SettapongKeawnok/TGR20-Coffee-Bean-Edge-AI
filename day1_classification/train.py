import argparse
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from infer import (
    MODEL_CLASSES,
    SUPPORTED_EXTENSIONS,
    extract_image_bean_features,
    read_image_with_exif,
)


def load_training_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """อ่านภาพจากโฟลเดอร์แยกคลาสและสกัดฟีเจอร์ 21 ตัวของแต่ละเมล็ดกาแฟ"""
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for cls_idx, cls_name in enumerate(MODEL_CLASSES):
        cls_dir = data_dir / cls_name
        if not cls_dir.is_dir():
            continue

        img_paths = sorted(
            [
                p
                for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ],
            key=lambda p: p.name,
        )

        for img_path in img_paths:
            bgr_img = read_image_with_exif(img_path)
            feats = extract_image_bean_features(bgr_img)
            for row in feats:
                X_list.append(row)
                y_list.append(cls_idx)

    if not X_list:
        raise RuntimeError(f"No training samples found in {data_dir}")

    return np.asarray(X_list, dtype=np.float64), np.asarray(y_list, dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Random Forest Classifier for Coffee Bean Classification (TGR-33)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=".",
        help="โฟลเดอร์ข้อมูลฝึกสอนที่มีโฟลเดอร์ย่อยตามชื่อคลาสทั้ง 7",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="weights/coffee_rf.joblib",
        help="พาธสำหรับบันทึกไฟล์โมเดล .joblib",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data)
    out_file = Path(args.out)

    X, y = load_training_dataset(data_dir)
    print(f"Loaded {len(X)} bean samples with {X.shape[1]} features across {len(MODEL_CLASSES)} classes.")

    clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X, y)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_file)
    print(f"Saved model to {out_file}")


if __name__ == "__main__":
    main()
