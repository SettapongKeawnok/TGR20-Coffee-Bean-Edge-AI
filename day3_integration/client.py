"""
TopGun Competition - Complete Client Pipeline (HTTP + MQTT)
================================================================================
Pipeline Workflow:
  1. GET Image via HTTP      -> Fetches image binary + 'X-Image-ID' + 'X-Image-Name'
  2. Process Image (Model)   -> Runs CV/AI inference (polygon objects & defect counts)
  3. Send HTTP Submission    -> Posts polygon predictions to /api/v1/submit
  4. Send MQTT Submission    -> Publishes summary counts & defect_ratio via WebSocket MQTT
                                (published in parallel with step 3: neither waits for the other; one connection per image like client_test.py)

IMPORTANT CREDENTIALS NOTE:
  - HTTP Bearer Token: Your team's LOGIN PASSWORD for the competition website.
  - MQTT Key:          Generated inside the website (My Team / Dashboard).
                       *HTTP password and MQTT key are DIFFERENT!*

Usage:
  python client.py                      # one image, the server decides train/test (the mode that is open now)
  python client.py --loop 5             # five images in one run (model + MQTT connection are loaded once)
  python client.py --loop 0             # keep going until the server stops giving images (quota used up / closed)
  python client.py --mode train         # ask explicitly for a mode (GET /api/v1/image?mode=train)
  python client.py --mode test          # TEST mode uses the team's limited quota: only when the test is open!
  python client.py --wait 600           # start early: keep asking for up to 10 min until the server releases the first image
  python client.py --skip-mqtt          # HTTP only
================================================================================
"""

import argparse
import getpass
import os
import json
import ssl
import sys
import threading
import time
import uuid
import traceback
import webbrowser
from pathlib import Path

import cv2
import numpy as np

import infer  # our model pipeline (infer.py): ONNX Runtime YOLO11n-seg

HERE = Path(__file__).resolve().parent

try:
    import requests
except ImportError:
    raise SystemExit('Please install requests: python -m pip install requests')

try:
    import paho.mqtt.client as mqtt
except ImportError:
    raise SystemExit('Please install paho-mqtt: python -m pip install "paho-mqtt>=2,<3"')


# ==============================================================================
# 1. CONFIGURATION (Set your defaults here)
# ==============================================================================
# HTTP Evaluation Server
# DEFAULT_HTTP_URL = "http://127.0.0.1:8000"          # Competition API Domain (e.g. https://api.yourdomain.com)
DEFAULT_HTTP_URL = os.environ.get("TGR_HTTP_URL", "https://competition-api.example.com/")
DEFAULT_HTTP_TOKEN = os.environ.get("TGR_HTTP_TOKEN", "YOUR_TEAM_PASSWORD")           # Team login password for the website

# MQTT Broker (Summary Scores)
DEFAULT_MQTT_HOST = os.environ.get("TGR_MQTT_HOST", "competition-mqtt.example.com")         # Hostname only (no https://)
DEFAULT_TEAM_ID = "TGR-33"                            # Team ID (e.g. TEAM_01)
DEFAULT_MQTT_KEY = os.environ.get("TGR_MQTT_KEY", "YOUR_GENERATED_MQTT_KEY")        # Generated on website under My Team
DEFAULT_TRACK = "EdgeAI"                            # "Embedded", "EdgeAI", or "Market"
DEFAULT_EVENT = "Tesa2026-EdgeAI"                   # Event ID announced for the 20/11 test

# Model (our YOLO11n-seg ONNX pipeline, infer.py)
DEFAULT_WEIGHTS = "weights"                         # folder with best.onnx (relative to this file)
DEFAULT_W = infer.FUSE_W                            # 1.0 = seg model only (fast); 0.5 = + stage-2 classifier
# ==============================================================================

WAIT_UNTIL = [0.0]   # set by --wait
MODEL = {}   # filled by load_model() BEFORE the first image is requested (loading the model must not count as latency)

HTTP_HINTS = {
    401: "wrong team password (the HTTP token is the website LOGIN password, not the MQTT key)",
    403: "quota used up, or this mode is closed right now",
    408: "the result arrived too late (over the time the proctors allow)",
    409: "this image id was already submitted (never send the same image twice)",
    503: "the server is paused by the proctors",
}


def load_model(weights_dir: str, w: float):
    """Load the ONNX model once and warm it up, so the first image is as fast as the others."""
    wdir = Path(weights_dir)
    if not wdir.is_absolute():
        wdir = HERE / wdir
    sess, clf = infer.load_models(wdir, w)
    sess.run(None, {sess.get_inputs()[0].name: np.zeros(sess.get_inputs()[0].shape, np.float32)})  # warm-up
    MODEL.update(sess=sess, clf=clf, w=w)


def run_inference(image_bytes: bytes, img_name: str):
    """
    Runs our model on the image received over HTTP.

    Accepts:
        image_bytes (bytes): Raw bytes of the received image
        img_name (str): Original filename of the image (e.g. 'Parchment_test.jpg')

    Returns:
        tuple (predictions_dict, mqtt_summary_dict, latency_ms)
    If anything fails an EMPTY result is returned (so a submission is still sent in time).
    """
    start_time = time.perf_counter()
    objects, label = [], None
    try:
        if len(image_bytes) == 0:
            raise ValueError("the server delivered an empty (0-byte) image")
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)   # EXIF orientation applied
        if img is None:
            raise ValueError("cannot decode the image")
        label, objects = infer.analyse(MODEL["sess"], MODEL["clf"], MODEL["w"], img)
    except Exception:
        print("[-] Model inference failed, submitting an empty result:", file=sys.stderr)
        traceback.print_exc()
        objects = []

    # 1. Prediction payload for HTTP Ground Truth evaluation (id / class / polygon per bean)
    http_predictions = {"image_name": img_name, "objects": infer.out_objects(objects)}
    # latency_ms (the value the score uses, MQTT) = everything we do after the image arrived: decode + model + polygons
    latency_ms = int(round((time.perf_counter() - start_time) * 1000))
    # 2. Counts (7 keys) + defect_ratio (non-good / all, 0.0 if no bean) for the MQTT scoreboard
    mqtt_summary = infer.mqtt_message(img_name, objects, latency_ms)
    return http_predictions, mqtt_summary, latency_ms


class MqttSession:
    """One MQTT connection (TESA WebSocket broker, port 443) opened BEFORE the first image and reused for every image."""

    def __init__(self, host, team_id, mqtt_key, track, event):
        self.host, self.team_id, self.key = host, team_id, mqtt_key
        self.topic = f"/event/{mqtt_key}/{track}/{event}"
        self.client = None
        self.lock = threading.Lock()
        self.acks = {}                                   # mid -> threading.Event
        self.errors = []

    def connect(self):
        connected, errors = threading.Event(), []

        def on_connect(client, userdata, flags, reason_code, properties):
            if reason_code.is_failure:
                errors.append(str(reason_code))
            connected.set()

        def on_publish(client, userdata, mid, reason_code, properties):
            if reason_code.is_failure:
                self.errors.append(str(reason_code))
            self.acks.setdefault(mid, threading.Event()).set()

        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{self.team_id}:python-{uuid.uuid4().hex[:12]}",
                        transport="websockets", protocol=mqtt.MQTTv5, reconnect_on_failure=True)
        c.username_pw_set(self.team_id, self.key)
        c.ws_set_options(path="/mqtt/")
        c.tls_set_context(ssl.create_default_context())
        c.connect_timeout = 10
        c.on_connect, c.on_publish = on_connect, on_publish
        c.connect(self.host, 443, keepalive=30)
        c.loop_start()
        self.client = c
        if not connected.wait(15):
            self.close()
            raise RuntimeError("MQTT connection timed out. Check host and credentials.")
        if errors:
            self.close()
            raise RuntimeError("MQTT login rejected: " + errors[0])

    def publish(self, payload_dict, timeout=15):
        payload_bytes = json.dumps(payload_dict).encode("utf-8")
        if len(payload_bytes) > 65536:
            raise ValueError("MQTT payload exceeds the broker's 64 KiB limit.")
        with self.lock:
            result = self.client.publish(self.topic, payload_bytes, qos=1, retain=False)
            ev = self.acks.setdefault(result.mid, threading.Event())
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError("MQTT publish failed: " + mqtt.error_string(result.rc))
        if not ev.wait(timeout):
            raise RuntimeError("MQTT publish: No acknowledgement received.")
        self.acks.pop(result.mid, None)
        if self.errors:
            raise RuntimeError("MQTT publish rejected: " + self.errors.pop(0))

    def close(self):
        if self.client is not None:
            try:
                self.client.disconnect()
                self.client.loop_stop()
            except Exception:
                pass
            self.client = None


def publish_mqtt(host: str, team_id: str, mqtt_key: str, track: str, event: str, payload_dict: dict):
    """The organisers' original one-shot publisher (client_test.py): connect, publish with QoS 1, wait for the ack, disconnect.
    Used as the fallback when the shared MqttSession could not deliver."""
    client_id = f"{team_id}:python-{uuid.uuid4().hex[:12]}"
    topic = f"/event/{mqtt_key}/{track}/{event}"
    payload_bytes = json.dumps(payload_dict).encode("utf-8")
    if len(payload_bytes) > 65536:
        raise ValueError("MQTT payload exceeds the broker's 64 KiB limit.")
    connected, acknowledged = threading.Event(), threading.Event()
    connect_errors, publish_errors = [], []

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            connect_errors.append(str(reason_code))
        connected.set()

    def on_publish(client, userdata, mid, reason_code, properties):
        if reason_code.is_failure:
            publish_errors.append(str(reason_code))
        acknowledged.set()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, transport="websockets",
                         protocol=mqtt.MQTTv5, reconnect_on_failure=False)
    client.username_pw_set(team_id, mqtt_key)
    client.ws_set_options(path="/mqtt/")
    client.tls_set_context(ssl.create_default_context())
    client.connect_timeout = 10
    client.on_connect = on_connect
    client.on_publish = on_publish
    started = False
    try:
        client.connect(host, 443, keepalive=30)
        client.loop_start()
        started = True
        if not connected.wait(15):
            raise RuntimeError("MQTT connection timed out. Check host and credentials.")
        if connect_errors:
            raise RuntimeError("MQTT login rejected: " + connect_errors[0])
        result = client.publish(topic, payload_bytes, qos=1, retain=False)
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError("MQTT publish failed: " + mqtt.error_string(result.rc))
        if not acknowledged.wait(15):
            raise RuntimeError("MQTT publish: No acknowledgement received.")
        if publish_errors:
            raise RuntimeError("MQTT publish rejected: " + publish_errors[0])
    finally:
        client.disconnect()
        if started:
            client.loop_stop()


def fetch_image(http_url, headers, mode, wait_until=0.0):
    """GET /api/v1/image. Returns (response or None, stop?).
    503 (paused) is waited out. 403 (closed / quota) stops the run, except before `wait_until` (--wait): then the test
    is probably not released yet, so ask again every 1.5 s (nothing is delivered with a 403, so no quota is used)."""
    params = {"mode": mode} if mode else None
    errors = tries = 0
    shown = 0
    while True:
        tries += 1
        try:
            resp = requests.get(f"{http_url}/api/v1/image", headers=headers, params=params, timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"[-] Connection Error: {e}")
            errors += 1
            if errors >= 3 and time.time() >= wait_until:
                return None, True
            time.sleep(1.0)
            continue
        if resp.status_code == 200:
            return resp, False
        hint = HTTP_HINTS.get(resp.status_code, "")
        waiting = (resp.status_code in (403, 503)) and time.time() < wait_until
        if not waiting or shown == 0 or tries % 20 == 0:
            print(f"[-] Failed to fetch image (HTTP {resp.status_code}): {resp.text.strip()[:200]}  {('-> ' + hint) if hint else ''}"
                  + (f"   (waiting, {int(wait_until - time.time())} s left)" if waiting else ""))
            shown += 1
        if resp.status_code == 503 and tries < 10 or waiting:   # paused / not released yet: ask again
            time.sleep(2.0 if resp.status_code == 503 else 1.5)
            continue
        return None, True


def submit_result(http_url, headers, payload):
    """POST /api/v1/submit. One retry only for a lost connection; 408/409/... are reported, never repeated."""
    for attempt in (1, 2):
        try:
            return requests.post(f"{http_url}/api/v1/submit", json=payload, headers=headers, timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"[-] HTTP Submit Error: {e}")
            if attempt == 2:
                return None
    return None


def process_one(args, http_url, headers, mqtt_session, creds, index):
    """One full round: GET -> model -> (POST || MQTT) -> keep results. Returns True to go on, False to stop."""
    print(f"\n{'#' * 70}\nImage #{index}\n{'#' * 70}" if (args.loop != 1) else "")
    # --------------------------------------------------------------------------
    # STEP 1: Fetch Image from HTTP Server
    # --------------------------------------------------------------------------
    print("[1/4] Fetching image from HTTP server...")
    t_start_req = time.time()
    img_resp, stop = fetch_image(http_url, headers, args.mode, wait_until=(WAIT_UNTIL[0] if index == 1 else 0.0))
    if img_resp is None:
        return False
    image_bytes = img_resp.content
    img_id = img_resp.headers.get("X-Image-ID")
    img_name = img_resp.headers.get("X-Image-Name", "image.jpg")
    mode = img_resp.headers.get("X-Mode", "train")
    dl_time = time.time() - t_start_req

    print(f"[+] Image Received successfully!")
    print(f"    - Image ID:       {img_id}")
    print(f"    - Image Name:     {img_name}")
    print(f"    - Mode:           {mode.upper()}" + ("   (counts against the TEST quota)" if mode == "test" else ""))
    print(f"    - Size:           {len(image_bytes):,} bytes")
    print(f"    - Transfer Time:  {dl_time:.3f}s")
    # (the image is saved to disk AFTER the submission, see below: disk writes must not count as latency)

    # --------------------------------------------------------------------------
    # STEP 2: Run Model Inference
    # --------------------------------------------------------------------------
    print(f"\n[2/4] Running model inference on '{img_name}'...")
    http_predictions, mqtt_summary, latency_ms = run_inference(image_bytes, img_name)
    print(f"[+] Inference complete ({latency_ms} ms)")
    print(f"    - Detected objects: {len(http_predictions.get('objects', []))}")
    print(f"    - Defect Ratio:     {mqtt_summary['defect_ratio']}")

    # --------------------------------------------------------------------------
    # STEP 4 (started first, in parallel with step 3): MQTT summary
    # --------------------------------------------------------------------------
    mqtt_result = {}

    def do_mqtt():
        try:
            if mqtt_session is not None and mqtt_session.client is not None:     # only with --mqtt-keep-open
                mqtt_session.publish(mqtt_summary)
            else:                                        # default: the organisers' one-shot publisher (proven in the rehearsals)
                publish_mqtt(args.mqtt_host, creds["team_id"], creds["mqtt_key"], args.track, args.event, mqtt_summary)
            mqtt_result["ok"] = True
        except Exception as first:
            if mqtt_session is None:
                mqtt_result["error"] = str(first)
                return
            try:                                          # shared session failed: fall back to the one-shot publisher
                publish_mqtt(args.mqtt_host, creds["team_id"], creds["mqtt_key"], args.track, args.event, mqtt_summary)
                mqtt_result["ok"] = True
            except Exception as e:
                mqtt_result["error"] = f"{e} (shared session: {first})"

    mqtt_thread = None
    if not args.skip_mqtt:
        mqtt_thread = threading.Thread(target=do_mqtt, daemon=True)
        mqtt_thread.start()

    # --------------------------------------------------------------------------
    # STEP 3: Submit Results to HTTP Server
    # --------------------------------------------------------------------------
    print(f"\n[3/4] Submitting predictions to HTTP server ({http_url}/api/v1/submit)...")
    sub_resp = submit_result(http_url, headers, {"img_id": img_id, "predictions": http_predictions})
    sub_data = {}
    ok_http = False
    if sub_resp is None:
        print("[-] HTTP Submission failed (no response).")
    elif sub_resp.status_code != 200:
        hint = HTTP_HINTS.get(sub_resp.status_code, "")
        print(f"[-] HTTP Submission rejected (HTTP {sub_resp.status_code}): {sub_resp.text.strip()[:200]}  {('-> ' + hint) if hint else ''}")
    else:
        ok_http = True
        sub_data = sub_resp.json()
        print(f"[+] HTTP Submission ACCEPTED!")
        print(f"    - Server Latency: {sub_data.get('duration_seconds')}s (delivery finish -> submit)")
        print(f"    - Received At:    {sub_data.get('received_at')}")

    # --------------------------------------------------------------------------
    # STEP 4 result
    # --------------------------------------------------------------------------
    if args.skip_mqtt:
        print("\n[4/4] MQTT sending skipped (--skip-mqtt flag active).")
    else:
        mqtt_thread.join(timeout=40)
        print(f"\n[4/4] MQTT summary ({args.mqtt_host}:443/mqtt/, topic /event/<MQTT_KEY>/{args.track}/{args.event}):")
        print(f"    {json.dumps(mqtt_summary)}")
        if mqtt_result.get("ok"):
            print("    [+] MQTT Broker acknowledged the message!")
        else:
            print(f"    [-] MQTT Publish Error: {mqtt_result.get('error', 'timed out')}")

    # Save image locally for inspection (after the submission, so it does not delay it)
    save_folder = HERE / "downloaded_images"
    save_folder.mkdir(exist_ok=True)
    save_path = save_folder / img_name
    save_path.write_bytes(image_bytes)
    print(f"    - Saved file:     {save_path}")

    # Keep the processed results (seg_mask, predictions.json, mqtt json, overlay) for checking against the real labels
    if not args.no_save_results:
        try:
            import results_store
            res_dir = results_store.save(HERE / args.results_dir, img_name, image_bytes, http_predictions,
                                         mqtt_summary, img_id=img_id, mode=mode, server=sub_data)
            print(f"[+] Results kept in: {res_dir}")
        except Exception as exc:
            print(f"[-] Could not keep the results: {exc}")

    # Rehearsal helper (only if live_score.py + gt/ are shipped next to this file, e.g. the Raspberry Pi test kit)
    if not getattr(args, "no_score", False) and (HERE / "live_score.py").exists():
        try:
            import live_score
            live_score.report(img_name, http_predictions.get("objects", []), image_bytes,
                              server_latency=sub_data.get("duration_seconds"), results_dir=HERE / args.results_dir)
        except Exception as exc:
            print(f"[-] Score check failed: {exc}")

    if args.show_image:
        # Opening a viewer before submission would consume the server time limit.
        try:
            if not webbrowser.open(save_path.resolve().as_uri(), new=2):
                print(f"[-] Could not open an image viewer. Open this file manually: {save_path}")
        except Exception as exc:
            print(f"[-] Could not open image: {exc}. Saved file: {save_path}")

    return ok_http or sub_resp is not None            # keep going unless the connection is gone


def print_stats(http_url, headers):
    try:
        st_resp = requests.get(f"{http_url}/api/v1/stats", headers=headers, timeout=5)
        if st_resp.status_code == 200:
            st_data = st_resp.json()
            print("\n" + "-" * 70)
            print(f"Current Team Statistics for '{st_data['team_name']}':")
            print(f"  * Train Mode -> Requested: {st_data['train_mode']['images_requested']} | Submitted: {st_data['train_mode']['submissions_received']}")
            print(f"  * Test Mode  -> Quota: {st_data['test_mode']['quota_limit']} | Submitted: {st_data['test_mode']['submissions_received']} | Remaining Attempts: {st_data['test_mode']['remaining_attempts']}")
            print("-" * 70)
    except Exception:
        pass


def main():
    for stream in (sys.stdout, sys.stderr):      # never crash on a non-UTF-8 console / pipe
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="TopGun Competition Client Pipeline (HTTP + MQTT)")
    parser.add_argument("--http-url", default=DEFAULT_HTTP_URL, help="HTTP Server base URL")
    parser.add_argument("--http-token", default=DEFAULT_HTTP_TOKEN, help="Team HTTP password")
    parser.add_argument("--team-id", default=DEFAULT_TEAM_ID, help="Team ID (e.g. TEAM_01)")
    parser.add_argument("--mqtt-key", default=DEFAULT_MQTT_KEY, help="MQTT Key generated from website")
    parser.add_argument("--mqtt-host", default=DEFAULT_MQTT_HOST, help="MQTT Host")
    parser.add_argument("--track", default=DEFAULT_TRACK, choices=["Embedded", "EdgeAI", "Market"], help="Track")
    parser.add_argument("--event", default=DEFAULT_EVENT, help="Event ID")
    parser.add_argument("--mode", choices=["train", "test"], default=None,
                        help="ask for this mode explicitly (GET /api/v1/image?mode=...). Default: the mode that is open on the server now")
    parser.add_argument("--loop", type=int, default=1, help="number of images to process in this run (0 = until the server stops giving images)")
    parser.add_argument("--wait", type=int, default=0, metavar="SECONDS",
                        help="for the FIRST image only: if the server answers 403/503 (test not released yet) keep asking for this many seconds")
    parser.add_argument("--mqtt-keep-open", action="store_true",
                        help="keep ONE MQTT connection open for all images (default: the organisers' one connection per image, as in the rehearsals)")
    parser.add_argument("--skip-mqtt", action="store_true", help="Skip MQTT publishing step")
    parser.add_argument("--show-image", action="store_true", help="Open the downloaded image after submitting results")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="folder with best.onnx")
    parser.add_argument("--w", type=float, default=DEFAULT_W, help="1.0 = seg model only, 0.5 = + stage-2 classifier")
    parser.add_argument("--results-dir", default="results", help="where the processed results are kept (results_store.py)")
    parser.add_argument("--no-save-results", action="store_true", help="do not keep the processed results")
    parser.add_argument("--no-score", action="store_true", help="do not score the image against gt/ (only when live_score.py is present)")
    args = parser.parse_args()

    http_url = args.http_url.rstrip("/")
    http_token = args.http_token
    team_id = args.team_id
    mqtt_key = args.mqtt_key

    # Check credentials
    if http_token == "YOUR_TEAM_PASSWORD":
        http_token = getpass.getpass("Enter Team HTTP Password (website login): ").strip()
    if not args.skip_mqtt and mqtt_key == "YOUR_GENERATED_MQTT_KEY":
        mqtt_key = getpass.getpass("Enter Team MQTT Key (generated on website): ").strip()

    print("=" * 70)
    print("TopGun Pipeline: HTTP Fetch -> Model Inference -> HTTP Submit + MQTT (parallel)")
    print(f"HTTP Server: {http_url}   mode: {args.mode or 'server default'}   images this run: {args.loop or 'until the server stops'}")
    print(f"MQTT Broker: {args.mqtt_host}:443/mqtt/ (Track: {args.track}, Event: {args.event})")
    print(f"Team ID:     {team_id}")
    print("=" * 70)

    # Load + warm up the model and open the MQTT connection BEFORE asking for the image:
    # the server starts its clock when the image is delivered, so nothing slow may happen after that.
    t_load = time.time()
    load_model(args.weights, args.w)
    print(f"Model loaded and warmed up in {time.time() - t_load:.1f}s (weights: {args.weights}, w={args.w}, "
          f"input {MODEL['sess'].get_inputs()[0].shape[2]} px, conf {infer.CONF})")

    mqtt_session = None
    if not args.skip_mqtt and args.mqtt_keep_open:
        try:
            mqtt_session = MqttSession(args.mqtt_host, team_id, mqtt_key, args.track, args.event)
            mqtt_session.connect()
            print("MQTT connected (kept open for all images)")
        except Exception as e:
            print(f"[-] MQTT pre-connect failed ({e}); each image will try its own connection.")
            mqtt_session = None

    WAIT_UNTIL[0] = time.time() + args.wait if args.wait > 0 else 0.0
    headers = {"Authorization": f"Bearer {http_token}"}
    creds = {"team_id": team_id, "mqtt_key": mqtt_key}
    done = 0
    try:
        while args.loop == 0 or done < args.loop:
            done += 1
            if not process_one(args, http_url, headers, mqtt_session, creds, done):
                done -= 1
                break
    finally:
        if mqtt_session is not None:
            mqtt_session.close()

    print_stats(http_url, headers)
    print(f"\nFinished: {done} image(s) processed.")
    if done == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
