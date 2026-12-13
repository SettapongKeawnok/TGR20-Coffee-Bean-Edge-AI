"""Fine-tune YOLO11n-seg on the Day 3 data (not needed for inference; needs ultralytics, torch, scipy).

   python train.py --data data.yaml --start weights/best.pt --epochs 30 --lr0 0.003 --name v4

data.yaml (YOLO-seg format, 7 classes, class names in this order):
   train: [<dir with images/ + labels/>, ...]       val: <dir>
   nc: 7
   names: ['black', 'broken', 'good', 'husk', 'immature', 'parchment', 'shell']

Training data used for the submitted weights (see README):
  real labelled photos (Day 1-3 train sets), close-up crops of them, synthetic mixed-class images and
  synthetic heaps of beans (beans cut from the TRAIN photos only, pasted with shadows / overlap).
The Day 3 `data.yaml` class order of the organisers differs: map names before training (see the PDF, page 4).
Output: runs/<name>/weights/last.pt  and  last.onnx  (ONNX opset 12; trained at 640, EXPORTED at 800 = the input size infer.py reads
from the ONNX file: finer masks, +0.02 IoU; copy it to weights/best.onnx).
"""
import argparse
from pathlib import Path

import torch


def export_onnx(pt, imgsz=800):
    """torch nightly needs dynamo=False for the ONNX export."""
    orig = torch.onnx.export

    def patched(*a, **k):
        k["dynamo"] = False
        return orig(*a, **k)

    torch.onnx.export = patched
    from ultralytics import YOLO
    return YOLO(str(pt)).export(format="onnx", imgsz=imgsz, opset=12, simplify=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", default="weights/best.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr0", type=float, default=0.003)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="day3")
    ap.add_argument("--export-size", type=int, default=800, help="ONNX input size (trained at 640, run at this size)")
    a = ap.parse_args()
    from ultralytics import YOLO
    device = int(a.device) if a.device.isdigit() else a.device
    YOLO(a.start).train(
        data=a.data, epochs=a.epochs, imgsz=640, batch=a.batch, device=device, workers=0, seed=42, lr0=a.lr0,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=180, translate=0.1, scale=0.9, shear=2.0,
        flipud=0.5, fliplr=0.5, mosaic=1.0, close_mosaic=10, mixup=0.1, copy_paste=0.3,
        project=str(Path(__file__).resolve().parent / "runs"), name=a.name, exist_ok=True)
    last = Path(__file__).resolve().parent / "runs" / a.name / "weights" / "last.pt"
    print("ONNX ->", export_onnx(last, a.export_size))


if __name__ == "__main__":
    main()
