"""Keep what the client produced for each image, in the page-8 layout (used by client.py, after the submission):

    <results_dir>/seg_mask/<image>.png    uint16, 0 = background, 1..N = bean N (rasterised from the polygons that were sent)
    <results_dir>/predictions.json        every image so far: image_name + objects [id, class, polygon]
    <results_dir>/mqtt/<image>.json       the MQTT summary that was published
    <results_dir>/vis/<image>.jpg         overlay
    <results_dir>/log.jsonl               one line per image: time, img_id, mode, beans, latency, server duration

Compare with the real labels with  verify_results.py  (Day3/).  Only numpy + OpenCV.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

import infer


def save(results_dir, img_name, image_bytes, predictions, mqtt_summary, img_id=None, mode=None, server=None, vis=True):
    out = Path(results_dir)
    for d in ("seg_mask", "mqtt") + (("vis",) if vis else ()):
        (out / d).mkdir(parents=True, exist_ok=True)
    stem = Path(img_name).stem
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    label = np.zeros((H, W), np.uint16)
    for o in predictions["objects"]:
        cv2.fillPoly(label, [np.array(o["polygon"], np.int32)], int(o["id"]))
    cv2.imwrite(str(out / "seg_mask" / f"{stem}.png"), label, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    (out / "mqtt" / f"{stem}.json").write_text(json.dumps(mqtt_summary), encoding="utf-8")
    if vis:
        cv2.imwrite(str(out / "vis" / f"{stem}.jpg"), infer.overlay(img, label, predictions["objects"]))

    pj = out / "predictions.json"
    allp = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else []
    allp = [p for p in allp if p.get("image_name") != img_name] + [predictions]      # same image again -> replace
    pj.write_text(json.dumps(allp, ensure_ascii=False), encoding="utf-8")

    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": img_name, "img_id": img_id, "mode": mode,
           "beans": len(predictions["objects"]), "latency_ms": mqtt_summary.get("latency_ms"),
           "server_duration_s": (server or {}).get("duration_seconds")}
    with open(out / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return out
