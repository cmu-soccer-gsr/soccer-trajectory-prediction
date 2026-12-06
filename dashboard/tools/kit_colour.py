#!/usr/bin/env python3
"""
Median shirt colour (CIELAB) of every tracker track in one clip, from the torso of its boxes
(grass pixels removed), sampled every 5th frame. Input to role_fix.py.

    python dashboard/tools/kit_colour.py --img-dir data/SNGS-047/img1 --who dashboard/clips/047/who.json --out kit_047.json
"""
import argparse, json, cv2, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--img-dir', required=True); ap.add_argument('--who', required=True); ap.add_argument('--out', required=True)
A = ap.parse_args()
w = json.load(open(A.who)); acc = {}
for f in range(0, len(w['frames']), 5):
    im = cv2.imread('%s/%06d.jpg' % (A.img_dir, f + 1))
    if im is None: continue
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    for e in w['frames'][f]:
        tid, x, y, bw, bh = e[:5]
        x0, x1 = int(x + .25 * bw), int(x + .75 * bw); y0, y1 = int(y + .15 * bh), int(y + .5 * bh)
        if x1 - x0 < 3 or y1 - y0 < 3 or x0 < 0 or y0 < 0: continue
        hh = hsv[y0:y1, x0:x1].reshape(-1, 3); ll = lab[y0:y1, x0:x1].reshape(-1, 3).astype(float)
        grass = (hh[:, 0] > 35) & (hh[:, 0] < 85) & (hh[:, 1] > 60)
        keep = ll[~grass]
        if len(keep) >= 10: acc.setdefault(tid, []).append(np.median(keep, 0).tolist())
json.dump({t: np.median(np.array(v), 0).round(1).tolist() + [len(v)] for t, v in acc.items()}, open(A.out, 'w'))
