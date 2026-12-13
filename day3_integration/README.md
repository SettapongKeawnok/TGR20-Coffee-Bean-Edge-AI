# team_33_day3 — Coffee bean instance segmentation + class per bean (YOLO11n-seg, ONNX Runtime)

Day 3 (Integration): กองเมล็ดคละคลาสบน Raspberry Pi → mask + class + polygon ต่อเม็ด, ส่งผลทาง HTTP และ MQTT

## ติดตั้ง (Raspberry Pi 4/5, 64-bit, CPU)
```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
inference ใช้ numpy, opencv-python-headless, onnxruntime (+ requests, paho-mqtt>=2 สำหรับ client.py) — ไม่ต้องใช้ PyTorch/Ultralytics

## รัน (argument 3 ตัวเหมือน Day 2)
```sh
python infer.py --input <test_folder/> --weights weights/ --out outputs/
```
ผลลัพธ์ใน `outputs/`:
| ไฟล์ | รายละเอียด |
|---|---|
| `seg_mask/<ภาพ>.png` | uint16, 0 = พื้น, 1..N = เม็ดที่ N (ขนาดเท่าภาพ) |
| `predictions.json` | ต่อภาพ `image_name` + `objects` [`id`, `class`, `polygon`] (ส่งทาง HTTP, หน้า 6) |
| `mqtt/<ภาพ>.json` | JSON ที่ publish ต่อภาพ: `image`, `latency_ms`, `counts` (7 คีย์), `defect_ratio` |
| `vis/<ภาพ>.jpg` | ภาพ overlay (ปิดด้วย `--no-vis`) |

ชื่อคลาสในผลลัพธ์เป็นตัวพิมพ์เล็กทั้งหมดตาม API_DOCS: `black, broken, good, husk, immature, parchment, shell`
(PDF หน้า 7 เขียน `Parchment` แต่เอกสาร API ที่ประกาศใช้ `parchment` เหมือน Day 2) `class` ใน predictions.json สะกดตรงกับคีย์ใน counts;
counts = จำนวนเม็ดแต่ละคลาสใน predictions.json = จำนวนเม็ดใน seg_mask

## client.py (HTTP + MQTT ในสคริปต์เดียว ตาม API_DOCS.md)
ต่อภาพ: `GET /api/v1/image` (ได้ภาพ + `X-Image-ID`, `X-Image-Name`, `X-Mode`) → โมเดล (`infer.py`) → `POST /api/v1/submit` (JSON polygon + class)
และ publish MQTT พร้อมกัน (WebSocket TLS `<MQTT_HOST>:443/mqtt/`, topic `/event/<MQTT_KEY>/<TRACK>/<EVENT>`, qos 1) — สองอย่างไม่รอกัน
เซิร์ฟเวอร์จับเวลาจากส่งภาพเสร็จถึงได้รับ JSON จึงโหลดโมเดล + warm-up + เปิดการเชื่อมต่อ MQTT ก่อนขอภาพแรก และบันทึกไฟล์ลงเครื่องหลังส่งผลแล้ว
```sh
pip install -r requirements.txt
python client.py                  # 1 ภาพ; โหมด train/test ให้เซิร์ฟเวอร์เลือก (ตามที่เปิดอยู่ตอนนั้น)
python client.py --loop 5         # 5 ภาพในการรันเดียว (โหลดโมเดลและต่อ MQTT ครั้งเดียว)
python client.py --loop 0         # วนจนกว่าเซิร์ฟเวอร์จะไม่ให้ภาพ (โควตาหมด/ปิดโหมด = HTTP 403 แล้วหยุดเอง)
python client.py --mode train     # ระบุโหมดเอง (GET /api/v1/image?mode=train); --mode test = โหมดทดสอบจริง (ใช้โควตา)
python client.py --wait 600       # เริ่มก่อนเวลา: ถ้าเซิร์ฟเวอร์ยังไม่ปล่อยภาพ (403/503) จะถามซ้ำทุก 1.5 วินาทีนาน 600 วินาที (เฉพาะภาพแรก)
python client.py --skip-mqtt      # HTTP อย่างเดียว
python client.py --event <EVENT>  # MQTT event (ค่าเริ่มต้น Tesa2026-EdgeAI ตามประกาศ 20/11); topic = /event/<MQTT_KEY>/EdgeAI/<EVENT>
python client.py --mode test --loop 0 --wait 900   # วันแข่ง 12:00-12:15: โหมด test, โควตา 5 ภาพ, นับผลส่งครั้งสุดท้าย
```
- ค่า URL / Team ID / HTTP password / MQTT key ตั้งผ่าน environment variable `TGR_HTTP_URL` `TGR_HTTP_TOKEN` `TGR_MQTT_HOST` `TGR_MQTT_KEY` หรือส่งทาง `--http-token` `--mqtt-key` (HTTP password กับ MQTT key คนละตัว)
- โหมด test ทุกการ GET ใช้โควตา 1 ครั้ง ไม่มีการ retry ซ้ำของ GET ที่ได้ภาพแล้ว และ `img_id` เดิมส่งซ้ำไม่ได้ (409); 503 (กรรมการหยุดระบบ) รอแล้วขอใหม่; 401/403/408/409 พิมพ์สาเหตุ
- MQTT: ใช้โค้ด publish ต้นฉบับของผู้จัด (client_test.py) เชื่อมต่อใหม่ต่อภาพ (ผ่านการซ้อมมาแล้ว) ส่งพร้อมกับ POST; ตัวเลือก `--mqtt-keep-open` เชื่อมค้างไว้ตลอดรอบ (ยังไม่ผ่านการทดสอบกับ broker จริง); MQTT ล้มเหลวไม่ทำให้ HTTP ช้าหรือหยุด
- ถ้าโมเดลล้ม หรือเซิร์ฟเวอร์ส่งภาพว่าง (0 ไบต์) จะส่งผลว่างทันที (ไม่ให้เกินเวลา)
- `latency_ms` ใน MQTT (ค่าที่ใช้คิดคะแนน latency) = เวลาตั้งแต่ได้รับภาพถึงได้ polygon ครบ (decode + โมเดล + polygon); เวลาของเซิร์ฟเวอร์ใช้ cross-check
`results_store.py` (ไม่บังคับ) เก็บสำเนาผลที่ส่งไว้ใน `results/` (`seg_mask/`, `predictions.json` รวมทุกภาพ = results.json, `mqtt/`, `vis/`, `log.jsonl`) ปิดด้วย `--no-save-results`

## Weights
`weights/best.pt` (Ultralytics, n960: ต่อจาก v6 เทรนที่ 960 ด้วยข้อมูลทุกชุด) และ `weights/best.onnx` (export **1216x928** (สูง x กว้าง) = สัดส่วน 3:4 ของภาพกล้อง, opset 12 — Pi ใช้ตัวนี้; ขนาด input อ่านจากไฟล์ ONNX เอง) — YOLO11n-seg 7 คลาส
(ชื่อคลาสตอนเทรน: black, broken, good, husk, immature, parchment, shell)
`weights/bean_cls.npz` ใช้เฉพาะเมื่อเปิด stage 2 (`--w 0.5`) ไม่จำเป็นโดยปริยาย

## Pipeline (คงที่ ไม่มี random augmentation/TTA)
1. อ่านภาพ (OpenCV, EXIF orientation) → ภาพแนวนอนหมุน 90° ให้ตรงกับโมเดลแนวตั้ง (ผลหมุนกลับแบบพิกเซลต่อพิกเซล) → letterbox 1216×928 → ONNX Runtime CPU 4 threads
2. objectness = ผลรวมคะแนนคลาส ≥ 0.40, NMS ไม่แยกคลาส (IoU 0.5), ตัดชิ้นที่เล็กกว่า 0.25 เท่าของพื้นที่กลาง (median) ของเมล็ดในภาพ (เศษ/ลายพื้นหลัง; เมื่อมี ≥ 5 เม็ด), mask จาก prototype → แก้ส่วนซ้อนทับ (คะแนนสูงชนะ) → polygon จาก `cv2.findContours`
3. คลาสของเม็ด = argmax ของคะแนนคลาสจากโมเดล (`--w 1.0` ค่าโดยปริยาย). `--w 0.5` เพิ่มตัวจำแนกสี/รูปทรง/พื้นผิว (ช้ากว่า ~0.7 s/ภาพบนโน้ตบุ๊ก)
4. `defect_ratio` = เม็ดที่ไม่ใช่ `good` ÷ เม็ดทั้งหมด (0.0 ถ้าไม่พบเม็ด) ตามตัวอย่าง client_test.py ของผู้จัด (แก้ที่ `DEFECT_CLASSES` ใน infer.py)
5. ภาพที่ไม่พบเม็ด: PNG ค่า 0 ทั้งภาพ, `objects: []`, counts เป็น 0 ทั้งหมด

## เทรน (ไม่จำเป็นตอน inference)
`python train.py --data data.yaml --start weights/best.pt` (ดูรายละเอียดใน train.py) — ข้อมูลเทรน: ภาพจริงที่มี mask label, ภาพซูม,
ภาพสังเคราะห์คละคลาสและกองเมล็ด (ตัดเมล็ดจากภาพ train เท่านั้น). ตัวจำแนก stage 2 (ไม่ใช้โดยปริยาย) เทรนด้วย `train_bean_cls.py` (ไม่รวมในแพ็กเกจนี้)

## ผลที่วัดได้ (ภาพที่ไม่ใช่ภาพ train; วัดบนโน้ตบุ๊ก ไม่ใช่ Pi)
- ภาพเต็มใบ 90 ภาพ (ภาพจริงเดี่ยว, คละ, กอง, กองหนาแน่น, พื้นหลัง 9 แบบ): IoU เฉลี่ย **0.934** (v6@800 เดิม 0.896)
- ภาพจริงชุดกันไว้ (newdata 5 ภาพ) IoU ≈ 0.95, ภาพจริงเมล็ดทีละคลาส ≈ 0.94, กองหนาแน่นสังเคราะห์ ≈ 0.91
- จุดอ่อน: ภาพซูมใกล้มาก (เมล็ดใหญ่เกินช่วงที่เทรน) ≈ 0.89 และพื้นหลังที่มีเศษปน (สังเคราะห์) ≈ 0.65
- เวลาบน Raspberry Pi (วัดเอง, `latency_ms` = decode + โมเดล + polygon, ไม่รวมเครือข่าย/เขียนไฟล์): median 0.77 s/ภาพ
