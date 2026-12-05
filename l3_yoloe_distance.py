import os, sys, threading, time
from collections import deque
import cv2, numpy as np
from ultralytics import YOLOE

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.18.23"
URL = f"http://{IP}:8080/video"
FOCAL_FILE = "focal_phone.txt"
REF_W = {"keyboard": 44.0, "mouse": 6.0, "bottle": 7.0, "backpack": 30.0, "handbag": 30.0, "suitcase": 45.0, "cell phone": 7.5, "cup": 8.0, "book": 16.0, "laptop": 35.0, "person": 40.0}
DEF_W, IMG_SZ, CONF = 15.0, 320, 0.35

focal = None
if os.path.exists(FOCAL_FILE):
    with open(FOCAL_FILE) as f:
        focal = float(f.read().strip())
    print(f"Saved focal = {focal:.1f}")

class LatestFrame:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok = None, True
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.02)

cam = LatestFrame(URL)
model = YOLOE("yoloe-11s-seg-pf.pt")
hist, prev = {}, time.time()
print("Press c to calibrate, q to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.02)
        continue
    frame = cam.frame.copy()
    res = model.predict(frame, imgsz=IMG_SZ, conf=CONF, retina_masks=False, verbose=False)[0]
    calib = None
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            cid = int(b.cls[0])
            name = res.names[cid] if getattr(res, "names", None) else model.names[cid]
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            px = max(x2 - x1, 1)
            w_cm = REF_W.get(name, DEF_W)
            lbl = f"{name} {conf:.2f}"
            if focal:
                q = hist.setdefault(name, deque(maxlen=8))
                q.append(focal * w_cm / px)
                lbl = f"{name} {np.mean(q):.0f} cm"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, lbl, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            if calib is None or conf > calib[0]:
                calib = (conf, name, px, w_cm)
    now = time.time()
    fps = 1.0 / max(now - prev, 1e-6)
    prev = now
    st = "Calibrated" if focal else "press c"
    cv2.putText(frame, f"FPS {fps:.1f} | {st} | q=quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Phone YOLOE Distance", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("c") and calib:
        _, name, px, w_cm = calib
        d = float(input(f"Distance to {name} (cm): "))
        focal = px * d / w_cm
        with open(FOCAL_FILE, "w") as f:
            f.write(str(focal))
        hist.clear()
        print(f"focal = {focal:.1f}")

cam.ok = False
cv2.destroyAllWindows()
