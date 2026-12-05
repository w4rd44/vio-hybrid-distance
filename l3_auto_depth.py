import sys, threading, time
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLOE

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.18.23"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else (290.0 / 449.0)
URL = f"http://{IP}:8080/video"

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

cam = LatestFrame(URL)
detector = YOLOE("yoloe-11s-seg-pf.pt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
proc = AutoImageProcessor.from_pretrained(mid, size={"height": 320, "width": 320})
dmodel = AutoModelForDepthEstimation.from_pretrained(mid).to(dev).eval()

depth_resized, count, prev = None, 0, time.time()
smoothed_dist = {}
print(f"Updated YOLOE + Auto Depth started (scale={SCALE:.4f}). Press q to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.01)
        continue
    frame = cv2.resize(cam.frame, (640, 480))
    h, w = frame.shape[:2]

    if depth_resized is None or count % 2 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
        with torch.no_grad():
            pred = dmodel(**inp).predicted_depth
        dmap = pred.squeeze().cpu().numpy()
        depth_resized = cv2.resize(dmap, (w, h), interpolation=cv2.INTER_LINEAR)
    count += 1

    res = detector.predict(frame, imgsz=256, conf=0.4, retina_masks=False, verbose=False)[0]
    if res.boxes is not None:
        for idx, b in enumerate(res.boxes):
            cid = int(b.cls[0])
            name = res.names[cid] if getattr(res, "names", None) else detector.names[cid]
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            patch = depth_resized[max(0, cy-4):min(h, cy+4), max(0, cx-4):min(w, cx+4)]
            raw_cm = float(np.median(patch)) * 100.0 * SCALE
            key = f"{name}_{idx}"
            prev_cm = smoothed_dist.get(key, raw_cm)
            dist_cm = 0.3 * prev_cm + 0.7 * raw_cm
            smoothed_dist[key] = dist_cm
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} {dist_cm:.0f} cm", (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    now = time.time()
    fps = 1.0 / max(now - prev, 1e-6)
    prev = now
    cv2.putText(frame, f"FPS {fps:.1f} | Calibrated Depth | q=quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Phone YOLOE + Auto Depth", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cam.ok = False
cv2.destroyAllWindows()
