#!/usr/bin/env python3
"""
Receiver accuracy by lead time, against SkillCorner's passing-option model, with
bootstrap confidence intervals over possessions.

    python scripts/lead_time_eval.py --data-dir ~/data/skillcorner/data/matches \
        --model results/possession_model.pt --out results/lead_time

Uses the test matches stored in the checkpoint's split. For every pass with a known
receiver, and every lead time d (frames between the prediction and the release frame),
it compares the model's top-1 receiver at frame (release - d) with SkillCorner's
passing-option pick for that possession, on exactly the same passes. Confidence
intervals come from resampling possessions (1,000 bootstrap draws).

Outputs: lead_time.csv, lead_time.json, lead_time.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from imputation.possession_model import PossessionModel, predict  # noqa: E402
from imputation.skillcorner import build_samples, concat, load_match  # noqa: E402

FPS = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--model", default=REPO / "results" / "possession_model.pt", type=Path)
    ap.add_argument("--out", default=REPO / "results" / "lead_time", type=Path)
    ap.add_argument("--max-lead", type=float, default=3.0, help="seconds")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    test = [str(m) for m in ck["split"]["test"]]
    model = PossessionModel()
    model.load_state_dict(ck["state_dict"])
    Ds = []
    for mid in test:
        m = load_match(a.data_dir / mid)
        D = build_samples(m)
        D["pids_of"] = m.pids[np.where(D["idx"] >= 0, D["idx"], 0)]
        Ds.append(D)
        print(mid, len(D["outcome"]), "frames", flush=True)
    D = concat(Ds)
    P = predict(model, D)

    meta = D["meta"]
    t = np.array([x[1] for x in meta]); fs = np.array([x[4] for x in meta]); fe = np.array([x[5] for x in meta])
    sc = np.array([x[6] for x in meta]); pos_id = np.array([f"{x[0]}_{x[3]}" for x in meta])
    has = D["rec"] >= 0
    rec = np.maximum(D["rec"], 0)
    top1 = P["rec"].argmax(1)
    hit = has & (top1 == rec)
    tgt = D["pids_of"][np.arange(len(rec)), rec]
    sc_hit = sc == tgt
    lead = fe - t

    rng = np.random.default_rng(0)
    rows = []
    for d in range(0, int(a.max_lead * FPS) + 1):
        s = has & (lead == d) & (sc >= 0)
        if s.sum() < 50:
            continue
        ids = pos_id[s]; h = hit[s].astype(float); g = sc_hit[s].astype(float)
        u, inv = np.unique(ids, return_inverse=True)
        bm, bs, bd = [], [], []
        for _ in range(a.boot):
            w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
            bm.append((w * h).sum() / w.sum()); bs.append((w * g).sum() / w.sum())
            bd.append(bm[-1] - bs[-1])
        q = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
        rows.append({"lead_s": d / FPS, "passes": int(s.sum()), "model": h.mean(), "model_ci": q(bm),
                     "skillcorner": g.mean(), "skillcorner_ci": q(bs), "diff": h.mean() - g.mean(), "diff_ci": q(bd)})
    # possession start, for reference
    s = has & (t == fs) & (sc >= 0)
    start = {"passes": int(s.sum()), "model": float(hit[s].mean()), "skillcorner": float(sc_hit[s].mean()),
             "mean_lead_s": float((lead[s] / FPS).mean())}
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "lead_time.csv", index=False)
    (a.out / "lead_time.json").write_text(json.dumps({"by_lead": rows, "possession_start": start,
                                                     "test_matches": test}, indent=1))
    pd.set_option("display.width", 200)
    print(df[["lead_s", "passes", "model", "skillcorner", "diff"]].round(3).to_string(index=False))
    print("diff 95% CI:", [(r["lead_s"], [round(x, 3) for x in r["diff_ci"]]) for r in rows])
    print("possession start:", start)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    x = df.lead_s
    for col, ci, lab, c in [("model", "model_ci", "Ours (updated every frame)", "#1d5bbf"),
                            ("skillcorner", "skillcorner_ci", "SkillCorner passing options (one call per possession)", "#b06f00")]:
        lo = [r[ci][0] for r in rows]; hi = [r[ci][1] for r in rows]
        ax.plot(x, df[col] * 100, "o-", ms=3, color=c, label=lab)
        ax.fill_between(x, np.array(lo) * 100, np.array(hi) * 100, color=c, alpha=0.15, lw=0)
    ax.invert_xaxis()
    ax.set_xlabel("Seconds before the pass is released")
    ax.set_ylabel("Receiver top-1 accuracy (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(a.out / "lead_time.png")


if __name__ == "__main__":
    main()
