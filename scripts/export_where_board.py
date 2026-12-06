"""Export the data for the Where Board (where/data.json).

Reads only files that are already committed:
  results/pipeline_eval/metrics_test_all.csv   imputation test metrics (clean, i.i.d. and measured noise)
  results/pipeline_noise/noise.json            GSR pipeline vs labels on the 58 valid clips
  explorer/impute.json, explorer/clip.json     gap-lab windows on SNGS-021 (for the worked examples)

    python scripts/export_where_board.py --root . --out where
"""
import argparse
import csv
import json
import math
from pathlib import Path

NOISE_ORDER = ["0.0", "0.25", "pipeline:0.5", "pipeline", "pipeline:1.5"]
METHODS = ["linear", "spline", "kalman", "kalman_debiased", "gru", "gru_pn"]


def load_metrics(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            key = r["noise_m"]
            out.setdefault(key, {}).setdefault(r["method"], []).append({
                "gap_s": float(r["gap_s"]),
                "ade": float(r["ade_m"]),
                "ci": float(r["ade_ci95_m"]),
                "med": float(r["ade_median_m"]),
                "track": float(r["ade_track_m"]),
                "n": int(r["n_windows"]),
            })
    for k in out:
        for m in out[k]:
            out[k][m].sort(key=lambda x: x["gap_s"])
    return {k: out[k] for k in NOISE_ORDER if k in out}


def r3(v):
    return round(float(v), 3)


def load_noise(path):
    n = json.load(open(path))
    s, c, g, t = n["summary"], n["calibration"], n["good_frames"], n["tracks"]
    return {
        "pairs": s["pairs"], "clips": s["sequences"],
        "bad_rate": r3(c["bad_frame_rate"]), "bad_err_median": r3(c["bad_error_median_m"]),
        "bad_in_long_bursts": r3(c["bursts"]["share_of_bad_frames_in_bursts_over_1s"]),
        "clips_over_half_bad": c["sequences_over_half_bad"], "clips_under_5pct_bad": c["sequences_under_5pct_bad"],
        "detector": {k: r3(v) for k, v in c["detector_any_player_off_pitch"].items()},
        "good_err_median": r3(g["error_m"]["median"]), "good_err_p90": r3(g["error_m"]["p90"]),
        "bias": [r3(v) for v in g["bias_m"]],
        "variance_share": {k: r3(v) for k, v in g["variance_share"].items()},
        "jitter": [r3(v) for v in g["residual"]["jitter_std_m_per_frame"]],
        "by_y": [{"bin": b["y_bin"], "n": b["n"], "err": r3(b["err_median"]), "bias_y": r3(b["bias_y"])} for b in g["by_gt_y"]],
        "by_height": [{"bin": b["h_bin"], "n": b["n"], "err": r3(b["err_median"])} for b in g["by_box_height"]],
        "recall": r3(t["recall_iou50"]), "precision": r3(t["precision_iou50"]),
        "id_changes": r3(t["pred_id_changes_per_gt_track"]),
        "gap_median": t["gap_frames"]["median"], "gap_p90": t["gap_frames"]["p90"],
        "gaps_n": t["gap_frames"]["n"], "gaps_le_1s": r3(t["gap_frames"]["share_le_1s"]),
        "per_clip": [{"clip": p["seq"], "bad": r3(p["bad_rate"])} for p in n["per_sequence"]],
    }


def load_examples(imp_path, clip_path, k=4):
    imp, clip = json.load(open(imp_path)), json.load(open(clip_path))
    W, G, GS = imp["window"], imp["gap"], imp["gapStart"]
    at = [{row[0]: (row[5], row[6]) for row in fr} for fr in clip["frames"]]
    cands = []
    for w in imp["windows"]:
        gt = [at[w["f0"] + i].get(w["t"]) for i in range(W)]
        if any(p is None for p in gt):
            continue
        # how much the hidden part bends away from a straight line: interesting examples first
        a, b = gt[GS - 1], gt[GS + G]
        dev = max(abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) /
                  (math.hypot(b[0] - a[0], b[1] - a[1]) + 1e-6) for p in gt[GS:GS + G])
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        # keep paths that read clearly: no step faster than 9 m/s, and the player keeps moving away from the start
        if max(math.dist(gt[i], gt[i + 1]) for i in range(W - 1)) > 9 / clip["fps"]:
            continue
        if not (math.dist(gt[0], gt[-1]) > math.dist(gt[0], gt[GS + G]) > math.dist(gt[0], gt[GS - 1])):
            continue
        cands.append((dev, dist, w, gt))
    # typical running gaps: the path bends 0.4 to 1.5 m away from a straight line over 4 m or more
    cands = [c for c in cands if 0.4 <= c[0] <= 1.5 and c[1] >= 4]
    cands.sort(key=lambda c: -c[1])
    picked, used = [], set()
    for dev, dist, w, gt in cands:
        if w["t"] in used:
            continue
        used.add(w["t"])
        role = clip["tracks"].get(str(w["t"]), {})
        ex = {"track": w["t"], "jersey": role.get("jersey"), "team": role.get("team"), "f0": w["f0"],
              "bend_m": r3(dev), "gt": [[r3(p[0]), r3(p[1])] for p in gt],
              "noise_cm": w["noise"], "pred": {}}
        for cond in ("clean", "noisy"):
            ex["pred"][cond] = {}
            for m, off in w["p"][cond].items():
                ex["pred"][cond][m] = [[r3(gt[GS + j][0] + off[2 * j] / 100), r3(gt[GS + j][1] + off[2 * j + 1] / 100)] for j in range(G)]
        picked.append(ex)
        if len(picked) == k:
            break
    return {"window": W, "gap": G, "gapStart": GS, "sigma": imp["sigma"], "fps": clip["fps"], "clip": clip["info"]["name"],
            "examples": picked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="where")
    a = ap.parse_args()
    root = Path(a.root)
    data = {
        "metrics": load_metrics(root / "results/pipeline_eval/metrics_test_all.csv"),
        "noise": load_noise(root / "results/pipeline_noise/noise.json"),
        "lab": load_examples(root / "dashboard/explorer/impute.json", root / "dashboard/explorer/clip.json"),
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out / "data.json", (out / "data.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
