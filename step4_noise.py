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

K = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])

WINDOW = 20
MIN_VIEWS = 6
MIN_BASELINE_M = 0.08
MIN_SPREAD = 0.002
GATE_PX = 80        # agle frame mein detection is se zyada na khiske
MIN_CONF = 0.5


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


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

dets_by_t = defaultdict(list)
for r in csv.DictReader(open("step2_detections.csv")):
    conf = float(r["conf"])
    if conf < MIN_CONF:
        continue
    cx = (float(r["x1"]) + float(r["x2"])) / 2
    cy = (float(r["y1"]) + float(r["y2"])) / 2
    dets_by_t[float(r["time"])].append((r["label"], conf, cx, cy, float(r["true_depth_m"])))


class Track:
    def __init__(self):
        self.rays = deque(maxlen=WINDOW)
        self.last_px = None
        self.last_t = -1e9


def normal_eq(rays):
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for ci, di in rays:
        P = np.eye(3) - np.outer(di, di)
        A += P
        b += P @ ci
    return A, b


def triangulate(rays):
    if len(rays) < MIN_VIEWS:
        return None
    centres = np.array([x[0] for x in rays])
    if np.linalg.norm(centres.max(0) - centres.min(0)) < MIN_BASELINE_M:
        return None
    A, b = normal_eq(rays)
    if np.linalg.eigvalsh(A / len(rays))[0] < MIN_SPREAD:
        return None
    p = np.linalg.solve(A, b)
    # galat rays hatao
    res = np.array([np.linalg.norm((np.eye(3) - np.outer(di, di)) @ (p - ci)) for ci, di in rays])
    keep = res <= max(2 * np.median(res), 0.03)
    if keep.sum() < MIN_VIEWS:
        return None
    if not keep.all():
        rays = [r for r, k in zip(rays, keep) if k]
        A, b = normal_eq(rays)
        if np.linalg.eigvalsh(A / len(rays))[0] < MIN_SPREAD:
            return None
        p = np.linalg.solve(A, b)
    return p


POS_NOISE = float(os.environ.get("POS_NOISE", "0"))   # meter
ROT_NOISE = float(os.environ.get("ROT_NOISE", "0"))   # degree
rng = np.random.default_rng(0)
_drift = np.zeros(3)


def noisy(c, R):
    global _drift
    _drift = _drift + rng.normal(0, POS_NOISE * 0.1, 3)
    c2 = c + rng.normal(0, POS_NOISE, 3) + _drift
    ang = np.deg2rad(rng.normal(0, ROT_NOISE, 3))
    return c2, R @ cv2.Rodrigues(ang)[0]


tracks = defaultdict(list)    # label -> [Track]
errors = defaultdict(list)    # label -> [(true_m, est_m)]

for t in sorted(dets_by_t):
    j = int(np.argmin(np.abs(gt_t - t)))
    if abs(gt_t[j] - t) > 0.02:
        continue
    c, R = noisy(gt_pos[j], gt_R[j])

    for label in tracks:
        tracks[label] = [tr for tr in tracks[label] if t - tr.last_t <= 1.0]
    used = set()

    for label, conf, cx, cy, z_true in dets_by_t[t]:
        best, bd = None, 1e9
        for tr in tracks[label]:
            if id(tr) in used or t - tr.last_t > 0.3:
                continue
            dpx = np.hypot(cx - tr.last_px[0], cy - tr.last_px[1])
            if dpx < GATE_PX and dpx < bd:
                best, bd = tr, dpx
        if best is None:
            best = Track()
            tracks[label].append(best)
        used.add(id(best))
        best.last_px, best.last_t = (cx, cy), t

        xy = cv2.undistortPoints(np.array([[[cx, cy]]], dtype=np.float64), K, DIST)[0, 0]
        d_cam = np.array([xy[0], xy[1], 1.0])
        d_w = R @ (d_cam / np.linalg.norm(d_cam))
        best.rays.append((c, d_w))

        p = triangulate(list(best.rays))
        if p is None:
            continue
        z_est = float((R.T @ (p - c))[2])
        if 0.1 < z_est < 5.0:
            errors[label].append((z_true, z_est))

print(f"\n{'class':12}{'n':>6}{'median |err|':>14}{'median %':>10}{'90th % err':>12}")
rows, allv = [], []
for label, v in sorted(errors.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v)
    allv.append(a)
    abs_cm = np.abs(a[:, 1] - a[:, 0]) * 100
    pct = np.abs(a[:, 1] - a[:, 0]) / a[:, 0] * 100
    print(f"{label:12}{len(a):6}{np.median(abs_cm):11.1f} cm{np.median(pct):9.1f}%{np.percentile(pct, 90):11.1f}%")
    rows.append([label, len(a), f"{np.median(abs_cm):.1f}", f"{np.median(pct):.1f}", f"{np.percentile(pct, 90):.1f}"])

if allv:
    a = np.vstack(allv)
    pct = np.abs(a[:, 1] - a[:, 0]) / a[:, 0] * 100
    print(f"{'ALL':12}{len(a):6}{np.median(np.abs(a[:, 1] - a[:, 0])) * 100:11.1f} cm{np.median(pct):9.1f}%{np.percentile(pct, 90):11.1f}%")

with open("step4_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["label", "n", "median_abs_err_cm", "median_err_pct", "p90_err_pct"])
    w.writerows(rows)
print("\nSaved: step4_results.csv")
