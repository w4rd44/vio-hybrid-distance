import csv, math, sys, threading, time
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLOE

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.18.23"
FOCAL_PX = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
DEPTH_SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else (290.0 / 449.0)
Q_NOISE = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
R_NOISE = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
URL = f"http://{IP}:8080/video"

CLASS_WIDTHS_CM = {
    "bottle": 7.0,
    "bottle cap": 3.5,
    "cup": 8.0,
    "cell phone": 7.5,
    "mouse": 6.5,
    "keyboard": 43.0,
    "laptop": 34.0,
    "book": 16.0,
}

class LatestFrame:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok = None, True
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok: self.frame = f
            else: time.sleep(0.01)

class Kalman1D:
    def __init__(self, init_val, q=1.5, r=8.0):
        self.x = init_val
        self.p = 25.0
        self.q = q
        self.r = r
    def update(self, z):
        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p
        return self.x, k

cam = LatestFrame(URL)
detector = YOLOE("yoloe-11s-seg-pf.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
proc = AutoImageProcessor.from_pretrained(mid, size={"height": 224, "width": 224})
dmodel = AutoModelForDepthEstimation.from_pretrained(mid).to(dev).eval()

log_file = open("kalman_test_log.csv", "w", newline="")
writer = csv.writer(log_file)
writer.writerow(["timestamp", "object", "mode", "raw_cm", "kalman_cm", "diff_cm", "kalman_gain"])

depth_resized, count, prev = None, 0, time.time()
tracks = {}
next_id = 1
print(f"Kalman Test started (q={Q_NOISE}, r={R_NOISE}). Logging to kalman_test_log.csv. Press q to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.01)
        continue
    frame = cv2.resize(cam.frame, (640, 480))
    h, w = frame.shape[:2]

    if depth_resized is None or count % 4 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
        with torch.no_grad():
            pred = dmodel(**inp).predicted_depth
        dmap = pred.squeeze().cpu().numpy()
        depth_resized = cv2.resize(dmap, (w, h), interpolation=cv2.INTER_LINEAR)
    count += 1

    res = detector.predict(frame, imgsz=256, conf=0.4, retina_masks=False, verbose=False)[0]
    active_tracks = {}

    if res.boxes is not None:
        for b in res.boxes:
            cid = int(b.cls[0])
            name = res.names[cid] if getattr(res, "names", None) else detector.names[cid]
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            box_w = max(x2 - x1, 1)

            width_cm = CLASS_WIDTHS_CM.get(name.lower())
            if width_cm is not None:
                raw_cm = (FOCAL_PX * width_cm) / box_w
                mode = "P"
            else:
                patch = depth_resized[max(0, cy-4):min(h, cy+4), max(0, cx-4):min(w, cx+4)]
                raw_cm = float(np.median(patch)) * 100.0 * DEPTH_SCALE
                mode = "D"

            matched_id = None
            best_dist = 60.0
            for tid, tr in tracks.items():
                if tr["name"] == name:
                    d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                    if d < best_dist:
                        best_dist = d
                        matched_id = tid

            if matched_id is not None:
                kf = tracks[matched_id]["kf"]
                dist_cm, gain = kf.update(raw_cm)
                active_tracks[matched_id] = {"name": name, "cx": cx, "cy": cy, "kf": kf}
            else:
                kf = Kalman1D(raw_cm, q=Q_NOISE, r=R_NOISE)
                dist_cm, gain = raw_cm, 1.0
                active_tracks[next_id] = {"name": name, "cx": cx, "cy": cy, "kf": kf}
                next_id += 1

            writer.writerow([f"{time.time():.3f}", name, mode, f"{raw_cm:.2f}", f"{dist_cm:.2f}", f"{abs(raw_cm - dist_cm):.2f}", f"{gain:.3f}"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} [{mode}] Raw:{raw_cm:.0f} | KF:{dist_cm:.0f}cm", (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    tracks = active_tracks
    now = time.time()
    fps = 1.0 / max(now - prev, 1e-6)
    prev = now
    cv2.putText(frame, f"FPS {fps:.1f} | q={Q_NOISE} r={R_NOISE} | q=quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.imshow("Kalman Filter Test", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cam.ok = False
log_file.close()
cv2.destroyAllWindows()
print("Saved log to kalman_test_log.csv")
