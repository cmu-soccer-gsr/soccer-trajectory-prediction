#!/usr/bin/env python3
"""
Does pass-receiver accuracy hold up on broadcast-style input?

    python scripts/broadcast_replay_eval.py --data-dir ~/data/skillcorner/data/matches \
        --cache-dir ~/data/skillcorner/cache --out results/broadcast_replay

Replays the held-out SkillCorner test matches through the possession model under
increasingly realistic broadcast conditions, and measures receiver top-1 accuracy on
exactly the same passes at each lead time (0 to 3 s before the release):

  clean     SkillCorner positions as released (off-camera players extrapolated by SkillCorner)
  mask      off-camera players (is_detected = False) removed; every position is re-estimated
            by a forward-only Kalman filter (constant velocity, velocity decays when unseen),
            so only frames up to the prediction time are used
  noise     mask + the position error measured on our GSR pipeline (results/pipeline_noise):
            bias + a shift shared by every player in a frame + a per-track offset (redrawn
            each time a player re-enters the view) + an AR(1) residual
  full      noise + detector misses (82% recall, short dropouts) + camera calibration
            failures (24% of frames, in bursts; every player is missing in a failed frame)

The ball gets the same shared shift and calibration failures, and the same forward-only filter. A pass whose receiver or
carrier cannot be built in a condition counts as a miss. Confidence intervals: 1,000
bootstrap draws over possessions, paired against clean.

Outputs: broadcast_replay.json, broadcast_replay.csv, broadcast_replay.png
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
NOISE_FPS = 25


def noise_params(path):
    s = json.loads(Path(path).read_text())
    g, c, summ = s["good_frames"], s["calibration"], s["summary"]
    to10 = lambda r: float(r) ** (NOISE_FPS / FPS)
    return {
        "bias": np.array(g["bias_m"]),
        "shift_std": np.array(g["frame_shift"]["std_m"]),
        "shift_rho": np.array([to10(v) for v in g["frame_shift"]["lag1_acf"]]),
        "offset_std": np.array(summ["track_offset_std_m"]),
        "resid_std": np.array(summ["residual_std_m"]),
        "resid_rho": to10(summ["residual_ar1_rho"]),
        "recall": summ["recall"],
        "bad_rate": c["bad_frame_rate"],
        "target_median": summ["good_error_median_m"],
    }


def calibrate(NP, seed=0):
    """Scale the four components together so the median error matches the measured one
    (the components were measured separately and overlap a little)."""
    rng = np.random.default_rng(seed)
    n = 200000
    e = (NP["bias"] + NP["shift_std"] * rng.standard_normal((n, 2)) + NP["offset_std"] * rng.standard_normal((n, 2))
         + NP["resid_std"] * rng.standard_normal((n, 2)))
    lo, hi = 0.1, 2.0
    for _ in range(40):
        k = (lo + hi) / 2
        med = np.median(np.linalg.norm(NP["bias"] + k * (e - NP["bias"]), axis=1))
        lo, hi = (k, hi) if med < NP["target_median"] else (lo, k)
    NP["scale"] = (lo + hi) / 2
    return NP


def ar1(rng, n, std, rho, shape=()):
    """AR(1) series of length n with stationary std (per axis)."""
    std, rho = np.asarray(std), np.asarray(rho)
    out = np.empty((n, *shape, 2))
    out[0] = std * rng.standard_normal((*shape, 2))
    inno = std * np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        out[t] = rho * out[t - 1] + inno * rng.standard_normal((*shape, 2))
    return out


def markov_mask(rng, n, shape, p_bad, mean_bad_frames):
    """Boolean (n, *shape): True = missing, in bursts with the given rate and mean length."""
    leave = 1.0 / mean_bad_frames
    enter = p_bad * leave / (1 - p_bad)
    out = np.zeros((n, *shape), bool)
    cur = rng.random(shape) < p_bad
    for t in range(n):
        out[t] = cur
        r = rng.random(shape)
        cur = np.where(cur, r >= leave, r < enter)
    return out


def kalman_forward(z, obs, r_std, q_acc=3.0, tau=1.0, raw_when_seen=True):
    """Forward-only constant-velocity Kalman filter per player.
    z (n, P, 2) measurements, obs (n, P) bool. Returns filtered positions (n, P, 2),
    nan before a player's first observation. With raw_when_seen the measurement itself is
    used whenever the player is seen (so the camera shift stays shared by everyone in the
    frame) and the filter only fills the gaps. Velocity decays with time constant tau
    while unseen, so long gaps drift to a stop instead of running away."""
    n, P, _ = z.shape
    dt = 1.0 / FPS
    damp = np.exp(-dt / tau)
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Fd = F.copy(); Fd[2, 2] = Fd[3, 3] = damp
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    Q = G @ G.T * q_acc ** 2
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = np.diag(np.asarray(r_std, float) ** 2)
    x = np.zeros((P, 4)); Pc = np.tile(np.eye(4) * 100.0, (P, 1, 1))
    started = np.zeros(P, bool); unseen = np.zeros(P)
    out = np.full((n, P, 2), np.nan, np.float32)
    for t in range(n):
        o = obs[t]
        # predict (damped velocity for players not seen in the previous frame)
        Fp = np.where((unseen > 0)[:, None, None], Fd, F)
        x = np.einsum("pij,pj->pi", Fp, x)
        Pc = np.einsum("pij,pjk,plk->pil", Fp, Pc, Fp) + Q
        # first sighting: initialise
        new = o & ~started
        if new.any():
            x[new] = 0; x[new, :2] = z[t, new]
            Pc[new] = np.diag([R[0, 0], R[1, 1], 25.0, 25.0])
            started |= new
        upd = o & ~new
        if upd.any():
            S = np.einsum("ij,pjk,lk->pil", H, Pc[upd], H) + R
            K = np.einsum("pij,kj,pkl->pil", Pc[upd], H, np.linalg.inv(S))
            y = z[t, upd] - x[upd, :2]
            x[upd] = x[upd] + np.einsum("pij,pj->pi", K, y)
            Pc[upd] = Pc[upd] - np.einsum("pij,jk,pkl->pil", K, H, Pc[upd])
        unseen = np.where(o, 0, unseen + 1)
        out[t, started] = x[started, :2]
        if raw_when_seen:
            out[t, o] = z[t, o]
    return out


def apply_condition(m, cond, rng, NP):
    """Return a copy of match m with positions / detection flags for the condition."""
    if cond == "clean":
        return m
    n, P = m.det.shape
    present = ~np.isnan(m.pos[..., 0])
    obs = m.det & present
    z = np.nan_to_num(m.pos.astype(float))
    ball = m.ball.astype(float).copy()
    r_std = np.array([0.1, 0.1])
    if cond in ("noise", "full", "shift_only", "track_only"):
        k = NP["scale"]
        shift = NP["bias"] + k * ar1(rng, n, NP["shift_std"], NP["shift_rho"])       # (n, 2)
        resid = k * ar1(rng, n, NP["resid_std"], NP["resid_rho"], (P,))               # (n, P, 2)
        # per-track offset, redrawn when a player re-enters the view
        entry = obs & ~np.vstack([np.zeros((1, P), bool), obs[:-1]])
        run = np.cumsum(entry, 0)
        offs = k * NP["offset_std"] * rng.standard_normal((int(run.max()) + 1, P, 2))
        off = offs[run, np.arange(P)[None, :]]
        if cond == "shift_only":
            off, resid = 0 * off, 0 * resid
        if cond == "track_only":
            shift = 0 * shift
        z = z + shift[:, None, :] + off + resid
        ball[:, :2] = ball[:, :2] + shift
        r_std = k * np.sqrt(NP["shift_std"] ** 2 + NP["offset_std"] ** 2 + NP["resid_std"] ** 2)
    if cond == "full":
        miss = markov_mask(rng, n, (P,), 1 - NP["recall"], mean_bad_frames=5)        # ~0.5 s dropouts
        bad = markov_mask(rng, n, (), NP["bad_rate"], mean_bad_frames=20)           # ~2 s calibration bursts
        obs = obs & ~miss & ~bad[:, None]
        ball[bad] = np.nan
    pos = kalman_forward(z, obs, r_std)
    # ball: same forward-only filter as the players (so ball and players are smoothed
    # alike), with a much larger acceleration allowance; height kept from the last value
    bobs = ~np.isnan(ball[:, 0])
    bxy = kalman_forward(np.nan_to_num(ball[:, None, :2]), bobs[:, None], r_std, q_acc=30.0, tau=0.5)[:, 0]
    bk = np.full_like(ball, np.nan)
    bk[:, :2] = bxy
    z_ = ball[:, 2].copy()
    for t in range(1, n):
        if np.isnan(z_[t]):
            z_[t] = z_[t - 1]
    bk[:, 2] = z_
    from dataclasses import replace
    return replace(m, pos=pos.astype(np.float32), det=obs, ball=bk.astype(np.float32))


def evaluate(model, matches, cond, seed, NP):
    rng = np.random.default_rng(seed)
    Ds = []
    for m in matches:
        mc = apply_condition(m, cond, rng, NP)
        D = build_samples(mc)
        D["pids_of"] = mc.pids[np.where(D["idx"] >= 0, D["idx"], 0)]
        Ds.append(D)
    D = concat(Ds)
    P = predict(model, D)
    top1 = P["rec"].argmax(1)
    pick = D["pids_of"][np.arange(len(top1)), top1]
    keys = [(x[0], x[1], x[3]) for x in D["meta"]]
    return dict(zip(keys, pick))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--cache-dir", default=None, type=Path)
    ap.add_argument("--model", default=REPO / "results" / "possession_model.pt", type=Path)
    ap.add_argument("--noise", default=REPO / "results" / "pipeline_noise" / "noise.json", type=Path)
    ap.add_argument("--out", default=REPO / "results" / "broadcast_replay", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-lead", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--diagnose", action="store_true", help="also run the shared shift and the per-track error alone")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    NP = calibrate(noise_params(a.noise))
    print("noise scale", round(NP["scale"], 3), flush=True)

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    test = [str(x) for x in ck["split"]["test"]]
    model = PossessionModel(); model.load_state_dict(ck["state_dict"])
    matches = [load_match(a.data_dir / mid, a.cache_dir) for mid in test]

    # reference set: passes with a known receiver in the clean data (same filter as lead_time_eval)
    Ds = []
    for m in matches:
        D = build_samples(m)
        D["pids_of"] = m.pids[np.where(D["idx"] >= 0, D["idx"], 0)]
        Ds.append(D)
    D = concat(Ds)
    meta = D["meta"]
    has = (D["rec"] >= 0) & (np.array([x[6] for x in meta]) >= 0)
    rec_pid = D["pids_of"][np.arange(len(meta)), np.maximum(D["rec"], 0)]
    ref = [(meta[i][0], meta[i][1], meta[i][3], int(rec_pid[i]), meta[i][5] - meta[i][1], f"{meta[i][0]}_{meta[i][3]}")
           for i in np.flatnonzero(has)]
    R = pd.DataFrame(ref, columns=["mid", "t", "ev", "rec", "lead", "pos"])
    R = R[R.lead <= int(a.max_lead * FPS)].reset_index(drop=True)
    keys = list(zip(R.mid, R.t, R.ev))

    conds = ["clean", "mask", "noise", "full"] + (["shift_only", "track_only"] if a.diagnose else [])
    hits = {}
    for c in conds:
        runs = []
        for s in range(1 if c == "clean" else a.seeds):
            pick = evaluate(model, matches, c, 100 + s, NP)
            runs.append(np.array([pick.get(k, -999) == r for k, r in zip(keys, R.rec)], float))
            print(c, "seed", s, "lead 0:", runs[-1][R.lead == 0].mean().round(3), "lead 1 s:", runs[-1][R.lead == 10].mean().round(3), flush=True)
        hits[c] = np.mean(runs, 0)

    rng = np.random.default_rng(0)
    rows = []
    for d in range(0, int(a.max_lead * FPS) + 1):
        s = (R.lead == d).values
        if s.sum() < 50:
            continue
        u, inv = np.unique(R.pos[s], return_inverse=True)
        W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(a.boot)]
        row = {"lead_s": d / FPS, "passes": int(s.sum())}
        for c in conds:
            h = hits[c][s]
            bm = [(w * h).sum() / w.sum() for w in W]
            row[c] = float(h.mean()); row[c + "_ci"] = np.percentile(bm, [2.5, 97.5]).tolist()
            if c != "clean":
                dd = [((w * h).sum() - (w * hits["clean"][s]).sum()) / w.sum() for w in W]
                row[c + "_minus_clean_ci"] = np.percentile(dd, [2.5, 97.5]).tolist()
        rows.append(row)
    df = pd.DataFrame(rows)
    df[["lead_s", "passes"] + conds].to_csv(a.out / "broadcast_replay.csv", index=False)
    (a.out / "broadcast_replay.json").write_text(json.dumps({"by_lead": rows, "test_matches": test, "seeds": a.seeds,
                                                            "noise_params": {k: np.asarray(v).tolist() for k, v in NP.items()}}, indent=1))
    pd.set_option("display.width", 200)
    print(df[["lead_s", "passes"] + conds].round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    lab = {"shift_only": "mask + shared camera shift only", "track_only": "mask + per-player error only", "clean": "SkillCorner positions", "mask": "+ broadcast visibility, forward-only fill",
           "noise": "+ measured pipeline noise", "full": "+ missed detections and calibration failures"}
    col = {"shift_only": "#8a8f94", "track_only": "#b06f00", "clean": "#15191d", "mask": "#1d5bbf", "noise": "#17895a", "full": "#cc3626"}
    for c in conds:
        ax.plot(df.lead_s, df[c] * 100, "o-", ms=3, color=col[c], label=lab[c])
        lo = [r[c + "_ci"][0] * 100 for r in rows]; hi = [r[c + "_ci"][1] * 100 for r in rows]
        ax.fill_between(df.lead_s, lo, hi, color=col[c], alpha=0.12, lw=0)
    ax.invert_xaxis(); ax.set_xlabel("Seconds before the pass is released"); ax.set_ylabel("Receiver top-1 accuracy (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(a.out / "broadcast_replay.png")


if __name__ == "__main__":
    main()
