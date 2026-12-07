#!/usr/bin/env python3
"""
Deeper analysis of the possession model on the test matches: lead-time curve with causal
baselines, a breakdown of receiver accuracy by situation, and a check of when
SkillCorner's passing-option estimate is computed.

    python scripts/possession_analysis.py --data-dir ~/data/skillcorner/data/matches \
        --model results/possession_model.pt --out results/possession_analysis

Outputs: analysis.json, lead_time.png, breakdown.png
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


def boot_ci(values, groups, n=1000, seed=0):
    """95% CI of a mean, resampling groups (possessions)."""
    u, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
        out.append((w * values).sum() / max(w.sum(), 1))
    return np.percentile(out, [2.5, 97.5]).tolist()


def skillcorner_timing(data_dir, mids):
    """Where SkillCorner's top-scored passing option sits in time, relative to the release."""
    rows = []
    for m in mids:
        ev = pd.read_csv(data_dir / m / f"{m}_dynamic_events.csv", low_memory=False)
        po = ev[ev.event_type == "player_possession"].set_index("event_id")[["frame_start", "frame_end"]]
        s = ev[ev.event_type == "passing_option"].dropna(subset=["passing_option_score"])
        s = s.join(po, on="associated_player_possession_event_id", rsuffix="_pos").dropna(subset=["frame_end_pos"])
        rows.append(s.loc[s.groupby("associated_player_possession_event_id").passing_option_score.idxmax()])
    t = pd.concat(rows)
    sec = lambda c: (t.frame_end_pos - t[c]) / FPS
    return {"possessions": int(len(t)),
            "window_start_median_s_before_release": float(sec("frame_start").median()),
            "window_end_within_0.2s_of_release": float((sec("frame_end") <= 0.2).mean()),
            "peak_frame_median_s_before_release": float(sec("peak_passing_option_frame").median()),
            "peak_frame_within_0.2s_of_release": float((sec("peak_passing_option_frame") <= 0.2).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--model", default=REPO / "results" / "possession_model.pt", type=Path)
    ap.add_argument("--out", default=REPO / "results" / "possession_analysis", type=Path)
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
    D = concat(Ds)
    P = predict(model, D)

    meta = D["meta"]
    t = np.array([x[1] for x in meta]); fs = np.array([x[4] for x in meta]); fe = np.array([x[5] for x in meta])
    sc = np.array([x[6] for x in meta]); pid = np.array([f"{x[0]}_{x[3]}" for x in meta])
    n = len(t); ar = np.arange(n)
    has = D["rec"] >= 0
    rec = np.maximum(D["rec"], 0)
    ag, mask = D["ag"], D["mask"]
    mate = mask & (ag[..., 4] > 0.5)
    opp = mask & (ag[..., 4] < 0.5)
    dist = np.linalg.norm(ag[..., :2], axis=-1)
    score = np.where(mate, P["rec"], -np.inf)
    rank = (score > score[ar, rec][:, None]).sum(1)
    hit1 = has & (rank == 0); hit3 = has & (rank < 3)
    nearest = np.where(mate, dist, np.inf).argmin(1)
    near_hit = has & (nearest == rec)
    sc_hit = sc == D["pids_of"][ar, rec]
    lead = fe - t

    # 1. lead-time curve with causal baselines
    rows = []
    for d in range(0, 31):
        s = has & (lead == d)
        s2 = s & (sc >= 0)
        if s.sum() < 50:
            continue
        rows.append({"lead_s": d / FPS, "passes": int(s.sum()),
                     "model_top1": float(hit1[s].mean()), "model_top1_ci": boot_ci(hit1[s].astype(float), pid[s]),
                     "model_top3": float(hit3[s].mean()), "nearest": float(near_hit[s].mean()),
                     "random": float((1 / np.maximum(mate[s].sum(1), 1)).mean()),
                     "skillcorner": float(sc_hit[s2].mean())})
    lt = pd.DataFrame(rows)

    # 2. breakdown at the release frame (last frame before the pass)
    r = has & (lead == 0)
    rv = ag[ar, rec]
    pass_len = dist[ar, rec]
    forward = rv[:, 0] > 2.0
    backward = rv[:, 0] < -2.0
    press = np.where(opp, dist, np.inf).min(1)
    is_nearest = nearest == rec
    visible = rv[:, 6] > 0.5
    n_mates_15 = (mate & (dist < 15)).sum(1)

    def grp(name, sel_list):
        out = []
        for lab, sel in sel_list:
            s = r & sel
            if s.sum() < 20:
                continue
            out.append({"group": name, "bin": lab, "passes": int(s.sum()), "share": float(s.sum() / r.sum()),
                        "model_top1": float(hit1[s].mean()), "nearest": float(near_hit[s].mean()),
                        "ci": boot_ci(hit1[s].astype(float), pid[s], 500)})
        return out

    br = []
    br += grp("Pass length", [("< 10 m", pass_len < 10), ("10-20 m", (pass_len >= 10) & (pass_len < 20)),
                              ("20-30 m", (pass_len >= 20) & (pass_len < 30)), ("> 30 m", pass_len >= 30)])
    br += grp("Direction", [("forward", forward), ("sideways", ~forward & ~backward), ("backward", backward)])
    br += grp("Receiver is nearest teammate", [("yes", is_nearest), ("no", ~is_nearest)])
    br += grp("Nearest opponent to carrier", [("< 2 m", press < 2), ("2-5 m", (press >= 2) & (press < 5)), ("> 5 m", press >= 5)])
    br += grp("Receiver seen by camera", [("yes", visible), ("no (estimated)", ~visible)])
    br += grp("Teammates within 15 m", [("0-2", n_mates_15 <= 2), ("3-4", (n_mates_15 >= 3) & (n_mates_15 <= 4)), ("5+", n_mates_15 >= 5)])

    # 3. outcome errors: when does the model see a loss coming
    y = D["outcome"]; pred = P["outcome"].argmax(1)
    oc = {}
    for lab, sel in [("start", t == fs), ("release", lead == 0), ("all frames", np.ones(n, bool))]:
        oc[lab] = {c: float((pred[sel & (y == i)] == i).mean()) for i, c in enumerate(["pass", "loss", "shot"]) if (sel & (y == i)).any()}
    loss_rel = (y == 1) & (lead == 0)
    loss_as_pass = float((pred[loss_rel] == 0).mean())

    # 4. confidence vs correctness at release
    conf = P["rec"][ar, np.where(mate, P["rec"], -np.inf).argmax(1)]
    calib = []
    for lo, hi in [(0, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        s = r & (conf >= lo) & (conf < hi)
        if s.sum() >= 20:
            calib.append({"conf": f"{lo:.1f}-{min(hi,1):.1f}", "passes": int(s.sum()), "mean_conf": float(conf[s].mean()),
                          "accuracy": float(hit1[s].mean())})

    res = {"test_matches": test, "lead_time": rows, "breakdown": br, "outcome_recall": oc,
           "loss_predicted_as_pass_at_release": loss_as_pass, "receiver_confidence": calib,
           "skillcorner_timing": skillcorner_timing(a.data_dir, test),
           "release_passes": int(r.sum())}
    (a.out / "analysis.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 200)
    print(lt[["lead_s", "passes", "model_top1", "model_top3", "nearest", "random", "skillcorner"]].round(3).iloc[::5].to_string(index=False))
    print(pd.DataFrame(br)[["group", "bin", "passes", "share", "model_top1", "nearest"]].round(3).to_string(index=False))
    print(json.dumps({k: res[k] for k in ["outcome_recall", "loss_predicted_as_pass_at_release", "receiver_confidence", "skillcorner_timing"]}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=220)
    x = lt.lead_s
    lo = [q["model_top1_ci"][0] * 100 for q in rows]; hi = [q["model_top1_ci"][1] * 100 for q in rows]
    ax.fill_between(x, lo, hi, color="#1d5bbf", alpha=0.15, lw=0)
    ax.plot(x, lt.model_top1 * 100, "o-", ms=2.5, color="#1d5bbf", label="Ours, top-1")
    ax.plot(x, lt.model_top3 * 100, "o--", ms=2, color="#1d5bbf", alpha=0.6, label="Ours, top-3")
    ax.plot(x, lt.nearest * 100, "s-", ms=2, color="#7b4fc4", label="Nearest teammate")
    ax.plot(x, lt.random * 100, ":", color="gray", label="Random teammate")
    ax.plot(x, lt.skillcorner * 100, "-", color="#b06f00", lw=1.2,
            label="SkillCorner (one estimate per possession,\ncomputed up to the release)")
    ax.invert_xaxis(); ax.set_ylim(0, 100)
    ax.set_xlabel("Seconds before the pass is released"); ax.set_ylabel("Receiver accuracy (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=6.5, loc="upper left", ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(a.out / "lead_time.png")

    bdf = pd.DataFrame(br)
    groups = list(dict.fromkeys(bdf.group))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), dpi=220)
    for ax, g in zip(axes.flat, groups):
        s = bdf[bdf.group == g]
        xs = np.arange(len(s))
        ax.bar(xs - 0.2, s.model_top1 * 100, 0.4, color="#1d5bbf", label="Ours")
        ax.errorbar(xs - 0.2, s.model_top1 * 100, yerr=[s.model_top1 * 100 - [c[0] * 100 for c in s.ci],
                    [c[1] * 100 for c in s.ci] - s.model_top1 * 100], fmt="none", ecolor="k", lw=0.6, capsize=1.5)
        ax.bar(xs + 0.2, s.nearest * 100, 0.4, color="#7b4fc4", alpha=0.7, label="Nearest teammate")
        ax.set_xticks(xs); ax.set_xticklabels([f"{b}\n(n={p})" for b, p in zip(s.bin, s.passes)], fontsize=6)
        ax.set_title(g, fontsize=7.5); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    axes.flat[0].set_ylabel("Receiver top-1 (%)"); axes.flat[3].set_ylabel("Receiver top-1 (%)")
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(a.out / "breakdown.png")


if __name__ == "__main__":
    main()
