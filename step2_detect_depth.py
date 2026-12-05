import csv
import os
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

CANDIDATES = [
    "~/vio_project/data/rgbd_dataset_freiburg1_desk",
    "~/Downloads/rgbd_dataset_freiburg1_desk",
]
ROOT = next((os.path.expanduser(p) for p in CANDIDATES
             if os.path.exists(os.path.expanduser(p) + "/rgb.txt")), None)
if ROOT is None:
    raise SystemExit("Dataset nahi mila. Folder ka path check karo.")
print("Dataset:", ROOT)

DEPTH_SCALE = 5000.0   # TUM depth PNG: 5000 = 1 meter


def read_list(path):
    items = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        t, f = line.split()[:2]
        items.append((float(t), f))
    return items


rgb = read_list(f"{ROOT}/rgb.txt")
depth = read_list(f"{ROOT}/depth.txt")
dts = np.array([t for t, _ in depth])

model = YOLO("yolo11n.pt")
out = open("step2_detections.csv", "w", newline="")
wr = csv.writer(out)
wr.writerow(["time", "label", "conf", "x1", "y1", "x2", "y2", "true_depth_m"])
stats = defaultdict(list)

for t, f in rgb:
    j = int(np.argmin(np.abs(dts - t)))
    if abs(dts[j] - t) > 0.02:
        continue
    frame = cv2.imread(f"{ROOT}/{f}")
    d = cv2.imread(f"{ROOT}/{depth[j][1]}", cv2.IMREAD_UNCHANGED).astype(np.float32) / DEPTH_SCALE

    res = model(frame, conf=0.4, verbose=False)[0]
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        bw, bh = max((x2 - x1) // 4, 1), max((y2 - y1) // 4, 1)
        patch = d[max(cy - bh, 0):cy + bh + 1, max(cx - bw, 0):cx + bw + 1]
        valid = patch[patch > 0]
        if valid.size == 0:
            continue
        z = float(np.median(valid))
        label = model.names[int(b.cls[0])]
        conf = float(b.conf[0])
        wr.writerow([f"{t:.4f}", label, f"{conf:.2f}", x1, y1, x2, y2, f"{z:.3f}"])
        stats[label].append(z)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {z * 100:.0f} cm", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("TUM + YOLO + true depth", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

out.close()
cv2.destroyAllWindows()
print("\nClass      detections   avg distance (m)")
for k, v in sorted(stats.items(), key=lambda kv: -len(kv[1])):
    print(f"{k:12}{len(v):8}{np.mean(v):14.2f}")
print("\nSaved: step2_detections.csv")
