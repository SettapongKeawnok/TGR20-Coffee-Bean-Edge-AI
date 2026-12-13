# team_33_day2 — Coffee bean instance segmentation (YOLO11n-seg, ONNX Runtime)

## ติดตั้ง (Raspberry Pi 4/5, 64-bit, CPU)
```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
ใช้เพียง numpy, opencv-python-headless, onnxruntime — ไม่ต้องติดตั้ง PyTorch/Ultralytics ตอน inference

## รัน
```sh
python infer.py --input test/ --weights weights/ --out outputs/
```
- `--input` โฟลเดอร์ภาพ (.jpg/.jpeg/.png ไม่สนตัวพิมพ์ ประมวลผลตามลำดับชื่อไฟล์)
- `--weights` โฟลเดอร์ที่มี `best.onnx` (โหลดไฟล์ `.onnx` ตัวแรกในโฟลเดอร์)
- `--out` โฟลเดอร์ผลลัพธ์ (สร้างให้ถ้ายังไม่มี ต้องไม่ใช่โฟลเดอร์เดียวกับ input)

ผลลัพธ์: `outputs/seg_mask/<ชื่อภาพ>.png` (uint16, 0=พื้นหลัง, 1..N=เม็ดที่ N, ขนาดเท่าภาพหลังใช้ EXIF orientation),
`outputs/predictions.json` (id/class/polygon ต่อเม็ด), `outputs/vis/` (ภาพ overlay)

## Weights
`weights/best.onnx` — YOLO11n-seg (7 คลาส: black, broken, good, husk, immature, parchment, shell) export ที่ imgsz 640, opset 12
ไม่มีไฟล์ประกอบอื่น ไม่ดาวน์โหลดโมเดลตอนรัน

## Preprocessing / Postprocessing (คงที่ ไม่มี random augmentation/TTA)
1. อ่านภาพด้วย OpenCV (ใช้ EXIF orientation) → letterbox 640×640 (pad 114) → RGB, หาร 255
2. รัน ONNX บน CPU 4 threads
3. objectness = ผลรวมคะแนนทุกคลาส (ไม่เกิน 1) ≥ 0.25, NMS แบบไม่แยกคลาส (IoU 0.6), คลาส = argmax
4. สร้าง mask จาก prototype → แปลงกลับพิกัดภาพเดิม → แก้ส่วนซ้อนทับ (คะแนนสูงชนะ)
   → เก็บส่วนที่ใหญ่สุดของแต่ละเม็ดและอุดรู เพื่อให้ polygon (cv2.findContours, CHAIN_APPROX_NONE) ตรงกับ mask
5. ภาพที่ไม่พบเม็ด: PNG ค่า 0 ทั้งภาพ และ `objects: []`
6. error (ไม่พบ input/weights, ไม่มีภาพ, อ่านภาพไม่ได้, ชื่อซ้ำ) → แสดง error และ exit code ≠ 0

## เทรน (ไม่จำเป็นตอน inference)
```sh
python make_zoom_aug.py <dataset>/train dataset_zoom/train 2   # สร้างภาพซูม 1.5-4x
python train.py                                                 # YOLO11n-seg, augmentation + วัด IoU ระหว่างเทรน
```
ต้องใช้ ultralytics, scipy และชุดข้อมูล `dataset_zoom/` (train/valid/valid_zoom + data.yaml)

หมายเหตุ: `outputs/` ในแพ็กเกจนี้เป็นตัวอย่างผลจากภาพทดสอบ 7 ภาพ
