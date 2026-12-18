import math, sys, threading, time
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLOE

SRC = sys.argv[1] if len(sys.argv) > 1 else "0"
FOCAL_PX = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
DEPTH_SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else (290.0 / 449.0)
PITCH_DEG = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
STRAIGHT_DEADBAND_DEG = 0.5

IS_CAM_INDEX = SRC.isdigit()
SOURCE = int(SRC) if IS_CAM_INDEX else (SRC if SRC.startswith("http") or SRC.startswith("rtsp") else f"http://{SRC}:8080/video")

TARGET_WIDTHS_CM = {
    "person": 45.0,
    "bottle": 7.5,
    "chair": 48.0,
    "poster": 50.0,
}

def normalize_target_label(raw_name):
    n = raw_name.strip().lower()
    if n in TARGET_WIDTHS_CM:
        return n
    if "bottle" in n:
        return "bottle"
    if "chair" in n:
        return "chair"
    if "poster" in n or "wall" in n:
        return "poster"
    if "person" in n:
        return "person"
    return None

def pitch_state(pitch_deg):
    if abs(pitch_deg) < STRAIGHT_DEADBAND_DEG:
        return "STRAIGHT", 1.0
    return "INCLINE", max(math.cos(math.radians(pitch_deg)), 0.25)

BOX_COLOR = (0, 200, 255)
TEXT_BG = (25, 25, 25)
TEXT_FG = (255, 255, 255)
WIN_NAME = "Unified View - Pitch & Distance"

class LatestFrame:
    def __init__(self, src, is_usb=False):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if is_usb else cv2.VideoCapture(src)
        if is_usb:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok = None, True
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.01)

class Kalman1D:
    def __init__(self, init_val, q=0.15, r=25.0):
        self.x = init_val
        self.p = 10.0
        self.q = q
        self.r = r
    def update(self, z):
        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p
        return self.x

def on_pitch_trackbar(val):
    global PITCH_DEG
    PITCH_DEG = float(val - 60)

cam = LatestFrame(SOURCE, is_usb=IS_CAM_INDEX)
detector = YOLOE("yoloe-11s-seg-pf.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
proc = AutoImageProcessor.from_pretrained(mid, size={"height": 224, "width": 224})
dmodel = AutoModelForDepthEstimation.from_pretrained(mid).to(dev).eval()

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
init_slider = int(max(0, min(120, round(PITCH_DEG + 60))))
cv2.createTrackbar("Pitch (-60..+60 deg)", WIN_NAME, init_slider, 120, on_pitch_trackbar)

depth_resized, count, prev = None, 0, time.time()
tracks = {}
next_id = 1
fps = 0.0
mode_name, cos_pitch = pitch_state(PITCH_DEG)
print(f"Unified Hybrid Distance started on source={SOURCE}, pitch={PITCH_DEG:+.1f} deg ({mode_name}). Press q to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.01)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    frame = cv2.resize(cam.frame, (640, 480))
    h, w = frame.shape[:2]
    mode_name, cos_pitch = pitch_state(PITCH_DEG)

    if depth_resized is None or count % 6 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
        with torch.no_grad():
            pred = dmodel(**inp).predicted_depth
        dmap = pred.squeeze().cpu().numpy()
        depth_resized = cv2.resize(dmap, (w, h), interpolation=cv2.INTER_LINEAR)
    count += 1

    res = detector.predict(frame, imgsz=320, conf=0.55, retina_masks=False, verbose=False)[0]
    matched_this_frame = set()
    detections_summary = []

    if res.boxes is not None:
        for b in res.boxes:
            cid = int(b.cls[0])
            raw_name = res.names[cid] if getattr(res, "names", None) else detector.names[cid]
            name = normalize_target_label(raw_name)
            if name is None:
                continue

            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            box_w = max(x2 - x1, 1)

            width_cm = TARGET_WIDTHS_CM.get(name)
            if width_cm is not None:
                eff_width_cm = width_cm * cos_pitch
                raw_cm = (FOCAL_PX * eff_width_cm) / box_w
                src_tag = "P"
            else:
                patch = depth_resized[max(0, cy - 5):min(h, cy + 5), max(0, cx - 5):min(w, cx + 5)]
                raw_cm = float(np.median(patch)) * 100.0 * DEPTH_SCALE
                src_tag = "D"

            matched_id = None
            best_dist = 80.0
            for tid, tr in tracks.items():
                if tid not in matched_this_frame and tr["name"] == name:
                    dist_px = math.hypot(cx - tr["cx"], cy - tr["cy"])
                    if dist_px < best_dist:
                        best_dist = dist_px
                        matched_id = tid

            if matched_id is None:
                matched_id = next_id
                next_id += 1
                tracks[matched_id] = {
                    "name": name,
                    "cx": cx,
                    "cy": cy,
                    "kf": Kalman1D(raw_cm),
                    "missed": 0,
                    "dist_cm": raw_cm,
                    "src": src_tag,
                }
            else:
                tr = tracks[matched_id]
                tr["cx"], tr["cy"] = cx, cy
                tr["dist_cm"] = tr["kf"].update(raw_cm)
                tr["missed"] = 0
                tr["src"] = src_tag

            matched_this_frame.add(matched_id)
            dist_m = tracks[matched_id]["dist_cm"] / 100.0
            detections_summary.append(f"ID{matched_id} {name}: {dist_m:.2f}m")

            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
            label = f"#{matched_id} {name} | {dist_m:.2f}m ({tracks[matched_id]['dist_cm']:.0f}cm) [{src_tag}]"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            tx1, ty1 = x1, max(24, y1 - th - 8)
            ty2 = ty1 + th + 8
            cv2.rectangle(frame, (tx1, ty1), (min(w - 1, tx1 + tw + 8), ty2), TEXT_BG, -1)
            cv2.putText(frame, label, (tx1 + 4, ty2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_FG, 2)

    stale_ids = []
    for tid, tr in tracks.items():
        if tid not in matched_this_frame:
            tr["missed"] += 1
            if tr["missed"] > 10:
                stale_ids.append(tid)
    for tid in stale_ids:
        del tracks[tid]

    now = time.time()
    dt = max(now - prev, 1e-6)
    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
    prev = now

    hud = f"MODE: {mode_name} | PITCH: {PITCH_DEG:+.1f} deg | FPS: {fps:.1f}"
    if detections_summary:
        hud += " | " + ", ".join(detections_summary[:3])
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (8, 8), (16 + hw, 18 + hh), TEXT_BG, -1)
    cv2.putText(frame, hud, (12, 12 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_FG, 2)

    cv2.imshow(WIN_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.ok = False
cv2.destroyAllWindows()
