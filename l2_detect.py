import threading
import time

import cv2
from ultralytics import YOLO

URL = "http://192.168.18.63:8080/video"


class LatestFrame:
    """Sab se naya frame rakhta hai, taake deri na ho."""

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
prev = time.time()

while True:
    if cam.frame is None:
        time.sleep(0.05)
        continue
    frame = cam.frame.copy()

    res = model(frame, conf=0.4, verbose=False)[0]
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        label = model.names[int(b.cls[0])]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {float(b.conf[0]):.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    now = time.time()
    cv2.putText(frame, f"FPS: {1 / (now - prev):.1f} | q = quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    prev = now
    cv2.imshow("Phone + YOLO", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.ok = False
cv2.destroyAllWindows()
