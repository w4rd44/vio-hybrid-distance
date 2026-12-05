import csv
import os
from collections import defaultdict, deque

import cv2
import numpy as np

CANDIDATES = [
    "~/vio_project/data/rgbd_dataset_freiburg1_desk",
    "~/Downloads/rgbd_dataset_freiburg1_desk",
]
ROOT = next((os.path.expanduser(p) for p in CANDIDATES
             if os.path.exists(os.path.expanduser(p) + "/groundtruth.txt")), None)
if ROOT is None:
    raise SystemExit("Dataset nahi mila.")

# TUM freiburg1 RGB camera calibration (official)
K = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])

WINDOW = 15          # pichle itne frames ki rays use hongi
MIN_VIEWS = 5
MIN_BASELINE_M = 0.05   # camera kam az kam itna hila ho
MIN_SPREAD = 0.002      # rays ke beech kam az kam itna angle (parallax)


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


# Ground truth = "perfect VIO" (camera ki position aur rukh)
gt_t, gt_pos, gt_R = [], [], []
for line in open(f"{ROOT}/groundtruth.txt"):
    if line.startswith("#") or not line.strip():
        continue
    v = list(map(float, line.split()))
    gt_t.append(v[0])
    gt_pos.append(v[1:4])
    gt_R.append(quat_to_R(*v[4:8]))
gt_t = np.array(gt_t)
gt_pos = np.array(gt_pos)

# Step 2 ki detections: har frame mein har class ki sab se pakki detection
frames = defaultdict(dict)   # time -> label -> (conf, cx, cy, true_depth)
for r in csv.DictReader(open("step2_detections.csv")):
    t, label, conf = float(r["time"]), r["label"], float(r["conf"])
    cx = (float(r["x1"]) + float(r["x2"])) / 2
    cy = (float(r["y1"]) + float(r["y2"])) / 2
    z = float(r["true_depth_m"])
    if label not in frames[t] or conf > frames[t][label][0]:
        frames[t][label] = (conf, cx, cy, z)

tracks = defaultdict(lambda: deque(maxlen=WINDOW))   # label -> [(centre, ray_dir_world)]
errors = defaultdict(list)    # label -> [(true_m, est_m)]

for t in sorted(frames):
    j = int(np.argmin(np.abs(gt_t - t)))
    if abs(gt_t[j] - t) > 0.02:
        continue
    c, R = gt_pos[j], gt_R[j]

    for label, (conf, cx, cy, z_true) in frames[t].items():
        xy = cv2.undistortPoints(np.array([[[cx, cy]]], dtype=np.float64), K, DIST)[0, 0]
        d_cam = np.array([xy[0], xy[1], 1.0])
        d_w = R @ (d_cam / np.linalg.norm(d_cam))
        tr = tracks[label]
        tr.append((c, d_w))
        if len(tr) < MIN_VIEWS:
            continue

        centres = np.array([x[0] for x in tr])
        if np.linalg.norm(centres.max(0) - centres.min(0)) < MIN_BASELINE_M:
            continue

        A = np.zeros((3, 3))
        b = np.zeros(3)
        for ci, di in tr:
            P = np.eye(3) - np.outer(di, di)
            A += P
            b += P @ ci
        if np.linalg.eigvalsh(A / len(tr))[0] < MIN_SPREAD:
            continue    # rays lagbhag parallel, triangulation bharosemand nahi

        p = np.linalg.solve(A, b)
        z_est = float((R.T @ (p - c))[2])   # camera ke aage ka fasla (depth jaisa)
        if 0.1 < z_est < 5.0:
            errors[label].append((z_true, z_est))

print(f"\n{'class':12}{'n':>6}{'median |err|':>14}{'median %':>10}{'90th % err':>12}")
rows = []
for label, v in sorted(errors.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v)
    abs_cm = np.abs(a[:, 1] - a[:, 0]) * 100
    pct = np.abs(a[:, 1] - a[:, 0]) / a[:, 0] * 100
    print(f"{label:12}{len(a):6}{np.median(abs_cm):11.1f} cm{np.median(pct):9.1f}%{np.percentile(pct, 90):11.1f}%")
    rows.append([label, len(a), f"{np.median(abs_cm):.1f}", f"{np.median(pct):.1f}", f"{np.percentile(pct, 90):.1f}"])

with open("step3_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "n", "median_abs_err_cm", "median_err_pct", "p90_err_pct"])
    w.writerows(rows)
print("\nSaved: step3_results.csv")
