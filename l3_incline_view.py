import math, sys, threading, time
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLOE

SRC = sys.argv[1] if len(sys.argv) > 1 else "0"
FOCAL_PX = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
DEPTH_SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else (290.0 / 449.0)
PITCH_DEG = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0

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

BOX_COLOR = (0, 200, 255)
TEXT_BG = (25, 25, 25)
TEXT_FG = (255, 255, 255)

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
            if ok: self.frame = f
            else: time.sleep(0.01)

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

cam = LatestFrame(SOURCE, is_usb=IS_CAM_INDEX)
detector = YOLOE("yoloe-11s-seg-pf.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
proc = AutoImageProcessor.from_pretrained(mid, size={"height": 224, "width": 224})
dmodel = AutoModelForDepthEstimation.from_pretrained(mid).to(dev).eval()

pitch_rad = math.radians(PITCH_DEG)
cos_pitch = max(math.cos(pitch_rad), 0.25)

depth_resized, count, prev = None, 0, time.time()
tracks = {}
next_id = 1
print(f"Incline Hybrid Distance started on source={SOURCE}, pitch={PITCH_DEG} deg. Press q to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.01)
        continue
    frame = cv2.resize(cam.frame, (640, 480))
    h, w = frame.shape[:2]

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
                # Slight foreshortening compensation when viewing on an incline
                eff_width_cm = width_cm * cos_pitch
                raw_cm = (FOCAL_PX * eff_width_cm) / box_w
                mode = "P"
            else:
                patch = depth_resized[max(0, cy-5):min(h, cy+5), max(0, cx-5):min(w, cx+5)]
                raw_cm = float(np.median(patch)) * 100.0 * DEPTH_SCALE
                mode = "D"

            matched_id = None
            best_dist = 80.0
            for tid, tr in tracks.items():
                if tid not in matched_this_frame and tr["name"] == name:
                    d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                    if d < best_dist:
                        best_dist = d
                        matched_id = tid

            if matched_id is not None:
                tr = tracks[matched_id]
                move_px = math.hypot(cx - tr["cx"], cy - tr["cy"])
                sx1 = int(0.7 * tr["bbox"][0] + 0.3 * x1)
                sy1 = int(0.7 * tr["bbox"][1] + 0.3 * y1)
                sx2 = int(0.7 * tr["bbox"][2] + 0.3 * x2)
                sy2 = int(0.7 * tr["bbox"][3] + 0.3 * y2)
                scx, scy = (sx1 + sx2) // 2, (sy1 + sy2) // 2

                if move_px < 3.5 and abs(raw_cm - tr["dist_cm"]) < 4.0:
                    dist_cm = tr["dist_cm"]
                else:
                    dist_cm = tr["kf"].update(raw_cm)

                tr.update({
                    "cx": scx, "cy": scy,
                    "bbox": (sx1, sy1, sx2, sy2),
                    "dist_cm": dist_cm,
                    "mode": mode,
                    "hits": tr["hits"] + 1,
                    "missed": 0,
                })
                matched_this_frame.add(matched_id)
            else:
                kf = Kalman1D(raw_cm)
                tracks[next_id] = {
                    "name": name,
                    "cx": cx, "cy": cy,
                    "bbox": (x1, y1, x2, y2),
                    "kf": kf,
                    "dist_cm": raw_cm,
                    "mode": mode,
                    "hits": 1,
                    "missed": 0,
                }
                matched_this_frame.add(next_id)
                next_id += 1

    for tid in list(tracks.keys()):
        if tid not in matched_this_frame:
            tracks[tid]["missed"] += 1
            if tracks[tid]["missed"] > 6:
                del tracks[tid]

    for tr in tracks.values():
        if tr["hits"] < 3 or tr["missed"] > 2:
            continue
        bx1, by1, bx2, by2 = tr["bbox"]
        label = f"{tr['name']} {tr['dist_cm']:.0f}cm [{tr['mode']}]"
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), BOX_COLOR, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx1, ty2 = bx1, max(by1 - 6, th + 8)
        ty1 = max(ty2 - th - 6, 0)
        cv2.rectangle(frame, (tx1, ty1), (min(w - 1, tx1 + tw + 8), ty2), TEXT_BG, -1)
        cv2.putText(frame, label, (tx1 + 4, ty2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_FG, 2)

    now = time.time()
    fps = 1.0 / max(now - prev, 1e-6)
    prev = now
    hud = f"FPS {fps:.1f} | Pitch {PITCH_DEG:.0f}deg | q=quit"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (8, 8), (16 + hw, 18 + hh), TEXT_BG, -1)
    cv2.putText(frame, hud, (12, 12 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_FG, 2)
    cv2.imshow("USB YOLOE + Hybrid Distance", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cam.ok = False
cv2.destroyAllWindows()
