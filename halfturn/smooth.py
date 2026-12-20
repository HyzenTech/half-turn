"""Smoothing of 2D keypoints over time (Phase 1), and loading the Kaggle pose results into DuckDB.

    python -m halfturn.smooth load      # kaggle/phase1/pose2d/*.npz -> table pose2d (raw and smoothed)

Each joint's track in a candidate's window is fitted, frame by frame, with a local quadratic over
+-half_window frames, weighted by RTMPose's keypoint score (points under min_score get no weight).
That fills short gaps, damps jitter and lets confident frames outvote unsure ones. Where the
weights near a frame add up to less than min_support, the smoothed point is left empty (nan)
rather than guessed. Defaults in configs/base.yaml (pose2d_smoothing).
"""
from __future__ import annotations

import argparse

import numpy as np

from halfturn.utils import load_config


def smooth_track(xy: np.ndarray, score: np.ndarray, half_window: int = 4, min_score: float = 0.3,
                 min_support: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """xy (T, J, 2) with nan for missing frames, score (T, J) -> smoothed (T, J, 2), support (T, J)."""
    T, J = score.shape
    w = np.where((score >= min_score) & np.isfinite(xy[..., 0]), score, 0.0)
    xy0 = np.nan_to_num(xy)
    out = np.full_like(xy0, np.nan, dtype=float)
    support = np.zeros((T, J))
    for t in range(T):
        lo, hi = max(0, t - half_window), min(T, t + half_window + 1)
        d = np.arange(lo, hi) - t
        # tricube kernel in time, times the score weights
        k = (1 - (np.abs(d) / (half_window + 1)) ** 3) ** 3
        W = w[lo:hi] * k[:, None]                                  # (n, J)
        support[t] = W.sum(0)
        A = np.stack([np.ones_like(d), d, d * d], 1).astype(float)  # (n, 3)
        for j in range(J):
            if support[t, j] < min_support or (W[:, j] > 0).sum() < 3:
                if support[t, j] >= min_support and (W[:, j] > 0).sum() > 0:
                    out[t, j] = (W[:, j, None] * xy0[lo:hi, j]).sum(0) / W[:, j].sum()   # weighted mean
                continue
            Aw = A * W[:, j, None]
            coef, *_ = np.linalg.lstsq(Aw.T @ A, Aw.T @ xy0[lo:hi, j], rcond=None)
            out[t, j] = coef[0]
    return out, support


def window_grid(frames: np.ndarray, kpts: np.ndarray, score: np.ndarray):
    """Put one candidate's poses on a frame grid from its first to last frame (missing frames nan, score 0)."""
    f0, f1 = int(frames.min()), int(frames.max())
    T = f1 - f0 + 1
    xy = np.full((T,) + kpts.shape[1:], np.nan)
    sc = np.zeros((T, kpts.shape[1]))
    xy[frames - f0], sc[frames - f0] = kpts, score
    return np.arange(f0, f1 + 1), xy, sc


def load(cfg: dict | None = None, run: str = "phase1", extra_runs: list[str] | None = None) -> None:
    """extra_runs: more pulled runs whose keypoints go into the same table (the classifier's top-up)."""
    import pandas as pd
    from halfturn.db import connect
    cfg = cfg or load_config()
    s = cfg["pose2d_smoothing"]
    src = cfg["paths"]["kaggle_out"] / run / "pose2d"
    con = connect(cfg)
    clip_of = dict(con.execute("SELECT candidate_id, clip FROM candidates").fetchall())
    parts = []
    files = sorted(src.rglob("SNGS-*.npz"))          # v1.1 keeps one folder per split
    for r in extra_runs or []:
        files += sorted((cfg["paths"]["kaggle_out"] / r / "pose2d").rglob("SNGS-*.npz"))
    for npz in files:
        d = np.load(npz)
        for cid in np.unique(d["candidate"]):
            m = d["candidate"] == cid
            frames, xy, sc = window_grid(d["frame"][m], d["kpts"][m], d["score"][m])
            sm, sup = smooth_track(xy, sc, s["half_window"], s["min_score"], s["min_support"])
            T, J = sc.shape
            parts.append(pd.DataFrame({
                "candidate_id": str(cid), "clip": clip_of.get(str(cid), npz.stem),
                "frame": np.repeat(frames, J), "joint": np.tile(np.arange(J), T),
                "x": xy[..., 0].ravel(), "y": xy[..., 1].ravel(), "score": sc.ravel(),
                "x_s": sm[..., 0].ravel(), "y_s": sm[..., 1].ravel(), "support": sup.ravel()}))
    df = pd.concat(parts, ignore_index=True)
    con.execute("CREATE OR REPLACE TABLE pose2d AS SELECT * FROM df")
    n = con.execute("""SELECT count(DISTINCT candidate_id), count(DISTINCT frame || candidate_id), count(*),
                              avg(score), avg(CASE WHEN x_s IS NULL OR isnan(x_s) THEN 1 ELSE 0 END)
                       FROM pose2d""").fetchone()
    con.close()
    print(f"pose2d: {n[0]} candidates, {n[1]} frames, {n[2]} joint rows; mean score {n[3]:.2f}; "
          f"smoothed points left empty {100 * n[4]:.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load")
    args = ap.parse_args(argv)
    if args.cmd == "load":
        load()


if __name__ == "__main__":
    main()
