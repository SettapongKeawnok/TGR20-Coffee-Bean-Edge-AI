# Team TGR-33 — Day 1: Coffee Bean Defect Classification

ระบบจำแนกประเภทความบกพร่องของเมล็ดกาแฟ (7 คลาส) สำหรับการแข่งขัน Day 1 พัฒนาให้รองรับการทำงานบน **Raspberry Pi 4 (CPU)** ตามข้อกำหนดใน `INFER_SPEC.md`

---

## 1. โครงสร้างโปรเจกต์

```text
team_TGR-33_day1/
├── README.md
├── requirements.txt
├── train.py
├── infer.py
├── weights/
│   └── coffee_rf.joblib
└── outputs/
```

---

## 2. วิธีติดตั้ง (Installation)

ติดตั้งเฉพาะไลบรารีสำหรับรัน Inference (`numpy`, `opencv-python-headless`, `Pillow`, `scikit-learn`, `joblib`):

```sh
pip install -r requirements.txt
```

---

## 3. ไฟล์โมเดล (Weights)

ไฟล์โมเดลที่ใช้ในการทำนายผลอยู่ในโฟลเดอร์ `weights/`:

- `weights/coffee_rf.joblib` — โมเดล `RandomForestClassifier` (`n_estimators=300`, `min_samples_leaf=2`, `class_weight='balanced'`, `n_features_in_=21`) สำหรับจำแนกเมล็ดกาแฟออกเป็น 7 คลาส (`good`, `shell`, `black`, `husk`, `broken`, `parchment`, `immature`)

---

## 4. ขั้นตอน Preprocessing และการสกัดฟีเจอร์ (Fixed Preprocessing)

1. **การจัดการ EXIF Orientation**: อ่านภาพด้วย `Pillow` และปรับทิศทางภาพตามข้อมูล EXIF (`ImageOps.exif_transpose`) ก่อนแปลงเข้าสู่ระบบสี BGR
2. **การปรับขนาดและตัดขอบ (Resize & Border Crop)**: ปรับขนาดภาพแบบคงที่ให้ด้านยาวสุดเท่ากับ `1024 px` (`cv2.INTER_AREA`) และตัดขอบนอก `5%` เพื่อป้องกันขอบโต๊ะหรือเงาขอบภาพรบกวน
3. **การแยกเมล็ดกาแฟจากพื้นหลัง (Bean Segmentation)**:
   - คำนวณค่าสีพื้นหลังกระดาษด้วยค่ามัธยฐานในปริภูมิสี `LAB`
   - คำนวณระยะห่างสีจากพื้นหลังแล้วแยกเมล็ดกาแฟด้วย `Otsu's Thresholding` ร่วมกับ `Morphological Close & Open`
4. **การสกัดฟีเจอร์ 21 ตัวต่อเมล็ด (21 Features)**:
   - `F00–F02`: ค่าเฉลี่ยสี `L, A, B` (ปริภูมิสี CIE LAB)
   - `F03–F05`: ส่วนเบี่ยงเบนมาตรฐาน `L, A, B`
   - `F06–F08`: ค่าเฉลี่ยสี `H, S, V` (ปริภูมิสี HSV)
   - `F09–F11`: ความต่างสีสัมพัทธ์เทียบกับพื้นหลัง (`dL, dA, dB`)
   - `F12–F15`: เปอร์เซ็นไทล์ความสว่างและความอิ่มตัวสี (`L_p10`, `L_p90`, `L_p90 - L_p10`, `S_p90`)
   - `F16–F18`: รูปทรงเรขาคณิต (`Circularity`, `Solidity`, `Aspect Ratio`)
   - `F19–F20`: ความขรุขระพื้นผิว (`Laplacian Variance`) และสัดส่วนพื้นที่ว่างในกรอบหมุน (`Box Deficit`)
5. **การรวมผลระดับภาพ (Image-level Aggregation)**: รวมความน่าจะเป็น (`predict_proba`) ของทุกเมล็ดในภาพเพื่อให้ได้ผลลัพธ์ **1 ภาพต่อ 1 คลาส** โดยไม่ใช้ Random Augmentation หรือ Test-Time Augmentation

---

## 5. คำสั่งรันมาตรฐาน (Inference Command)

```sh
python infer.py --input test/ --weights weights/ --out outputs/
```

### ผลลัพธ์ที่ได้ใน `outputs/`

```text
outputs/
├── predictions.csv
├── good/
├── shell/
├── black/
├── husk/
├── broken/
├── parchment/
└── immature/
```
