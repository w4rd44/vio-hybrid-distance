s = open("step3b_tracks.py").read()

noise_def = '''POS_NOISE = float(os.environ.get("POS_NOISE", "0"))   # meter
ROT_NOISE = float(os.environ.get("ROT_NOISE", "0"))   # degree
rng = np.random.default_rng(0)
_drift = np.zeros(3)


def noisy(c, R):
    global _drift
    _drift = _drift + rng.normal(0, POS_NOISE * 0.1, 3)
    c2 = c + rng.normal(0, POS_NOISE, 3) + _drift
    ang = np.deg2rad(rng.normal(0, ROT_NOISE, 3))
    return c2, R @ cv2.Rodrigues(ang)[0]


'''
s = s.replace("tracks = defaultdict(list)    # label", noise_def + "tracks = defaultdict(list)    # label", 1)
s = s.replace("    c, R = gt_pos[j], gt_R[j]\n", "    c, R = noisy(gt_pos[j], gt_R[j])\n", 1)
s = s.replace("step3b_results.csv", "step4_results.csv")
open("step4_noise.py", "w").write(s)
print("step4_noise.py ban gayi")
