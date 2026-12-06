#!/usr/bin/env python3
"""
Build one clip for the broadcast view of the dashboard (dashboard/clips/<id>/).

    python dashboard/tools/build_clip.py --clip-dir data/SNGS-047 --state baseline-valid-slim.pklz \
        --koshkina "koshkina_58/*/final_results.json" --gru results/pipeline_eval/gru_pn/gru_pn.pt

--clip-dir holds Labels-GameState.json and broadcast.mp4 (960x540, 25 fps, see
scripts/export_explorer_data.py for the ffmpeg command). Writes clip.json (labels),
forecast.json (per-frame pitch-to-image homography only), replay_gsr.json (possession
model, via scripts/record_gsr_clip.py), who.json (baseline tracker boxes with MMOCR and
Koshkina numbers, checked against the labels) and where_gru.json (gaps filled by the GRU).
"""
import argparse, json, sys, math, glob, zipfile, subprocess, shutil, tempfile
from pathlib import Path
import numpy as np, cv2, torch, pandas as pd
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument('--clip-dir', required=True, type=Path)
ap.add_argument('--state', required=True, help='baseline tracker state (.pklz)')
ap.add_argument('--koshkina', required=True, help='glob of Koshkina final_results.json files')
ap.add_argument('--gru', default=REPO / 'results/pipeline_eval/gru_pn/gru_pn.pt', type=Path)
ap.add_argument('--possession', default=REPO / 'results/possession_model.pt', type=Path)
ap.add_argument('--out-root', default=REPO / 'dashboard/clips', type=Path)
A = ap.parse_args()
src = A.clip_dir
cid = src.name.split('-')[-1]
out = A.out_root / cid; out.mkdir(parents=True, exist_ok=True)
TMP = tempfile.mkdtemp()

# ---- clip.json (same as export_explorer_data part 1)
lab = json.loads((src / 'Labels-GameState.json').read_text())
images = sorted(lab['images'], key=lambda im: im['file_name'])
frame_of = {str(im['image_id']): i for i, im in enumerate(images)}
n = len(images); frames = [[] for _ in range(n)]; meta = {}
for o in lab['annotations']:
    f = frame_of.get(str(o['image_id']))
    if f is None or o.get('supercategory') != 'object': continue
    at = o.get('attributes') or {}; role = at.get('role')
    if role in (None, 'other'): continue
    b, p = o['bbox_image'], o.get('bbox_pitch') or {}
    x, y = p.get('x_bottom_middle'), p.get('y_bottom_middle')
    tid = o['track_id']
    meta.setdefault(tid, {'role': role, 'team': at.get('team'), 'jersey': at.get('jersey')})
    frames[f].append([tid, int(b['x']), int(b['y']), int(b['w']), int(b['h']),
                      None if x is None else round(x, 3), None if y is None else round(y, 3)])
C = {'info': lab['info'], 'fps': 25, 'n': n, 'width': 1920, 'height': 1080, 'tracks': meta, 'frames': frames}
(out / 'clip.json').write_text(json.dumps(C, separators=(',', ':')))

# ---- homography per frame (same as export_forecasts), with temporal fill for missing
homs = []
for fs in frames:
    P = np.array([[x, y] for t, bx, by, bw, bh, x, y in fs if x is not None], np.float64)
    I = np.array([[bx + bw / 2, by + bh] for t, bx, by, bw, bh, x, y in fs if x is not None], np.float64)
    H = cv2.findHomography(P, I, cv2.RANSAC, 8.0)[0] if len(P) >= 4 else None
    homs.append(None if H is None else [round(v, 7) for v in (H / H[2, 2]).ravel()[:8].tolist()])
(out / 'forecast.json').write_text(json.dumps({'homography': homs}, separators=(',', ':')))
print(cid, 'frames', n, 'no-H', sum(h is None for h in homs))

# ---- possession model replay (record_gsr_clip)
subprocess.run([sys.executable, str(REPO / 'scripts/record_gsr_clip.py'), '--explorer', str(out), '--model',
                str(A.possession), '--out', str(out / 'replay_gsr.json')], check=True)

# ---- who.json: baseline pipeline + Koshkina numbers
z = zipfile.ZipFile(A.state)
z.extract('%s.pkl' % cid, TMP)
d = pd.read_pickle(Path(TMP) / ('%s.pkl' % cid))
d = d[d.track_id.notna() & (d.ignored == False)]
d['fr'] = d.image_id.astype(int) % 1000000 - 1
K = {}
for fpath in glob.glob(A.koshkina):
    K.update({k: v for k, v in json.load(open(fpath)).items() if k.startswith(cid + '-')})
def iou(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0])); ih = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
    i = iw*ih; u = a[2]*a[3] + b[2]*b[3] - i; return i/u if u > 0 else 0
roles = {'player': 0, 'goalkeeper': 1, 'referee': 2}; teams = {'left': 0, 'right': 1}; RN = list(roles)
wf = [[] for _ in range(n)]
for fr, g in d.groupby('fr'):
    if fr < 0 or fr >= n: continue
    gt = frames[fr]
    for _, r in g.iterrows():
        x, y, w, h = [float(v) for v in r.bbox_ltwh]
        jn = r.jersey_number; jn = None if jn is None or (isinstance(jn, float) and math.isnan(jn)) else str(int(float(jn)))
        kv = K.get('%s-%d' % (cid, int(r.track_id)), -1); kn = None if str(kv) == '-1' else str(kv)
        best, bi = 0, None
        for e in gt:
            v = iou((x, y, w, h), e[1:5])
            if v > best: best, bi = v, e
        gj = meta[bi[0]].get('jersey') if bi is not None and best >= .5 else None
        gr = meta[bi[0]]['role'] if bi is not None and best >= .5 else None
        chk = lambda p: None if not gj else (-1 if p is None else int(p == gj))
        role = roles.get(r.role, 0)
        rok = None if gr is None and role != 1 else (int(gr == RN[role]) if gr else 0)
        wf[fr].append([int(r.track_id), round(x), round(y), round(w), round(h), teams.get(r.team, 2), role, jn, chk(jn), kn, chk(kn), rok])
json.dump({'fps': 25, 'frames': wf}, open(out / 'who.json', 'w'), separators=(',', ':'))

# ---- GRU gap fill
from src.imputation.gru import GRUImputer, linear_fill
ck = torch.load(A.gru, map_location='cpu', weights_only=False)
m = GRUImputer(hidden=ck['hidden']); m.load_state_dict(ck['state_dict']); m.eval()
pos = {}
for f, fr in enumerate(frames):
    for e in fr:
        if meta[e[0]]['role'] in ('ball',) or e[5] is None: continue
        pos.setdefault(e[0], {})[f] = (e[5], e[6])
og = [[] for _ in range(n)]; ng = 0
for tid, dd in pos.items():
    fs = sorted(dd)
    for a, b in zip(fs, fs[1:]):
        L = b - a - 1
        if L < 1: continue
        pre = []
        k = a
        while k in dd and a - k < 25: pre.insert(0, k); k -= 1
        post = []
        k = b
        while k in dd and k - b < 25: post.append(k); k += 1
        fl = pre + list(range(a + 1, b)) + post
        y = torch.tensor([[dd.get(f, (0, 0)) for f in fl]], dtype=torch.float32)
        s = len(pre)
        with torch.no_grad():
            filled, hid = linear_fill(y, torch.tensor([s]), torch.tensor([L])); p = m(filled, hid)[0].numpy()
        for j in range(L):
            og[a + 1 + j].append([tid, round(float(p[s + j, 0]), 2), round(float(p[s + j, 1]), 2), L])
        ng += 1
json.dump({'frames': og}, open(out / 'where_gru.json', 'w'), separators=(',', ':'))
if (src / 'broadcast.mp4').exists(): shutil.copy(src / 'broadcast.mp4', out / 'broadcast.mp4')
from collections import Counter
print(cid, lab['info']['action_class'], lab['info']['game_time_start'], 'gaps', ng,
      'kosh', Counter(e[10] for fr in wf for e in fr), 'mmocr', Counter(e[8] for fr in wf for e in fr))
