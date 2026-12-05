
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# Phone IP can be passed on the command line:
#   python l3_distance.py 192.168.18.63
IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.18.63"
URL = f"http://{IP}:8080/video"
FOCAL_FILE = "focal_phone.txt"

# Objects we measure. A group can match several YOLO classes.
GROUPS = {
    "keyboard": ["keyboard"],
    "mouse": ["mouse"],
    "bottle": ["bottle"],
    "bag": ["backpack", "handbag", "suitcase"],
}
NAME_TO_GROUP = {n: g for g, names in GROUPS.items() for n in names}
ORDER = list(GROUPS.keys())

# ---- Ask the real width (cm) of every object, all on ONE line ----
print("\nEnter the REAL width (cm) of each object in this order:")
print("   " + "   ".join(ORDER))
while True:
    parts = input("Type 4 numbers on ONE line (example: 44 6 7 30): ").split()
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        vals = []
    if len(vals) == len(ORDER) and all(v > 0 for v in vals):
        break
    print(f"Please type exactly {len(ORDER)} numbers separated by spaces.")
widths = dict(zip(ORDER, vals))
print("Widths (cm):", widths)

# Load a saved calibration if it exists
focal = None
if os.path.exists(FOCAL_FILE):
    with open(FOCAL_FILE) as f:
        focal = float(f.read())
    print(f"Saved calibration found, focal = {focal:.1f} (press 'c' to recalibrate)")


class LatestFrame:
    """Reads the stream in a background thread and keeps only the newest frame."""

    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.frame = None
        self.ok = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.05)


cam = LatestFrame(URL)
model = YOLO("yolo11n.pt")
hist = {}   # group -> last few distance readings (for smoothing)
prev = time.time()
print("\nVideo window is starting. Press 'c' in the video window to calibrate, 'q' to quit.")

while True:
    if cam.frame is None:
        time.sleep(0.05)
        continue
    frame = cam.frame.copy()

    # Detect objects, keep the most confident box per group
    res = model(frame, conf=0.4, verbose=False)[0]
    best = {}   # group -> (conf, x1, y1, x2, y2)
    for b in res.boxes:
        name = model.names[int(b.cls[0])]
        g = NAME_TO_GROUP.get(name)
        if g is None:
            continue
        conf = float(b.conf[0])
        if g not in best or conf > best[g][0]:
            best[g] = (conf, *map(int, b.xyxy[0]))

    calib = None   # best candidate for calibration in this frame
    for g, (conf, x1, y1, x2, y2) in best.items():
        px = max(x2 - x1, 1)   # box width in pixels
        text = f"{g} {conf:.2f}"
        if focal:
            # distance = focal_length_px * real_width / width_in_pixels
            q = hist.setdefault(g, deque(maxlen=8))
            q.append(focal * widths[g] / px)
            text = f"{g} {np.mean(q):.0f} cm"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if calib is None or conf > calib[0]:
            calib = (conf, g, px)

    now = time.time()
    status = "Calibrated" if focal else "press c to calibrate"
    cv2.putText(frame, f"FPS {1 / (now - prev):.1f} | {status} | q = quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    prev = now
    cv2.imshow("Phone distance", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        if calib is None:
            print("Put a keyboard / mouse / bottle / bag in view before calibrating")
        else:
            _, g, px = calib
            print(f"\n>>> Now type, in THIS TERMINAL, how far the '{g}' is from the camera (cm)")
            try:
                d = float(input("Distance (cm): "))
                focal = px * d / widths[g]
                with open(FOCAL_FILE, "w") as f:
                    f.write(str(focal))
                hist.clear()
                print(f"Calibration done. focal = {focal:.1f}")
            except ValueError:
                print("That was not a number. Press 'c' and try again.")

cam.ok = False
cv2.destroyAllWindows()
