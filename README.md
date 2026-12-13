# Coffee Bean Defect Detection on Raspberry Pi — TESA Top Gun Rally #20

Edge AI system that finds every coffee bean in a photo and classifies it into one of 7 defect classes, running on a Raspberry Pi CPU. Built for the **Edge Intelligence track of TESA Top Gun Rally #20** (15–21 Nov 2026, KMITL Prince of Chumphon Campus), a national embedded-systems competition in Thailand. The 2026 theme was an AIoT platform for Chumphon Robusta coffee.

**Result:** Bronze level · 34th of 56 teams (team TGR-33, KMITL)

| Official score report | Score |
|---|---|
| **Track 2 – Edge Intelligence (my track)** | **18.07 / 26** |
| Track 1 – Embedded Systems | 21.43 / 26 |
| Track 3 – Next-Gen Market (Agentic Trading) | 11.77 / 26 |
| Presentation | 7.72 / 10 |
| Project Management | 8.38 / 10 |
| Special Problem | 2 / 2 |
| **Total** | **69.37** |
| System Integration score (scored separately) | 67.90 / 100 |

| | Task | Approach | Runs on |
|---|---|---|---|
| [Day 1](day1_classification/) | One photo of a single class → predict that class | Classical CV segmentation + 21 color/shape/texture features + Random Forest | Raspberry Pi 4, CPU |
| [Day 2](day2_segmentation/) | Mask + polygon + class for every bean | YOLO11n-seg exported to ONNX, custom post-processing | Raspberry Pi 4/5, ONNX Runtime |
| [Day 3](day3_integration/) | Live integration: fetch images from the organizer's API, segment mixed-class piles, submit over HTTP and MQTT | Day 2 model retrained on mixed and dense synthetic piles + an API client | Raspberry Pi 5, ONNX Runtime |

Classes: `black`, `broken`, `good`, `husk`, `immature`, `parchment`, `shell`

![Day 3 model output: mixed classes and a loose pile](docs/images/day3_results.jpg)
*Day 3 model output, one color per class. Left: mixed classes spaced apart. Right: a pile with touching and overlapping beans.*

## My role

Team project. **I was responsible for the Edge AI part:** the models, inference pipelines and deployment on the Raspberry Pi 5.

## Day 3 pipeline

```mermaid
flowchart LR
    A["Competition API"] -->|"GET image"| B["client.py"]
    B --> C["infer.py: letterbox, YOLO11n-seg ONNX"]
    C --> D["Post-process: NMS, mask cleanup, polygons, counts"]
    D -->|"POST polygons + classes"| A
    D -->|"MQTT: counts, defect ratio, latency"| E["Scoreboard broker"]
```

- The model is loaded and warmed up, and the MQTT connection is opened, **before** the first image is requested, so none of that counts toward the scored latency.
- The HTTP submit and the MQTT publish run in parallel, and a failed MQTT publish never blocks HTTP.
- Fixed preprocessing (no test-time augmentation), as the rules require. Landscape images are rotated to match the portrait model and the result is rotated back pixel-for-pixel.

### Measured results (Day 3 model, on images not used for training)

| Metric | Value |
|---|---|
| Mean mask IoU, 90 full images (single-class, mixed, piles, dense piles, 9 backgrounds) | 0.934 |
| Held-out real photos | ≈ 0.95 IoU |
| Latency on Raspberry Pi (decode + model + polygons) | median 0.77 s / image |
| Weak spots | very close zoom ≈ 0.89; backgrounds with debris ≈ 0.65 |

## Key engineering decisions

- **Too little data.** Only 3 photos per class were provided, so training data was built from synthetic piles: individual beans cut out of the training photos and pasted onto real backgrounds, with zoom augmentation. Results were measured on layouts and photos held out from training.
- **ONNX Runtime instead of PyTorch on the Pi.** The Day 2 and Day 3 inference needs only `numpy`, `opencv-python-headless` and `onnxruntime`. The YOLO-seg post-processing (prototype masks, overlap resolution, polygons) is implemented directly in NumPy/OpenCV.
- **Profiling on the actual device.** Each stage (read, model, post-processing, write) was benchmarked on a Raspberry Pi 5 to choose the input size and to cut post-processing time.

## How this was built

I developed this with AI coding assistants (Claude, Gemini and Antigravity) using a spec → design → code workflow that I set up. The assistants wrote most of the code. I made the design decisions, ran the experiments on a GPU laptop and the Pi, validated the results and made every submission decision. The workflow and its rules are described in [docs/ai-workflow.md](docs/ai-workflow.md).

## Repository layout

```
day1_classification/   submitted Day 1 package (README in Thai)
day2_segmentation/     submitted Day 2 package
day3_integration/      submitted Day 3 package + API client
docs/                  AI workflow and agent rules
```

Each day folder runs on its own:

```sh
pip install -r requirements.txt
python infer.py --input <images>/ --weights weights/ --out outputs/
```

The competition's images and problem documents belong to the organizers and are not included here. To run `day3_integration/client.py` you would need your own competition credentials, set as `TGR_HTTP_URL`, `TGR_HTTP_TOKEN`, `TGR_MQTT_HOST` and `TGR_MQTT_KEY`.

## Credits and license

- YOLO11 by [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). The models in this repo were trained with it.
- The MQTT publish code in `day3_integration/client.py` is adapted from the organizer's example client.
