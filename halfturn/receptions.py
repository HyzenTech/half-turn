"""Reception candidates from GSR labels only (Phase 1), and check 4 once Hafiz has reviewed them.

    python -m halfturn.receptions find      # table candidates, for every clip in table positions
    python -m halfturn.receptions score     # check 4 from private/review/*.json -> results/check4.md

A frame's holder is the nearest player or goalkeeper with the ball in reach: within reach_m on the
pitch, or the ball's centre at the bottom of his box (widened by reach_box), which still works when
the ball's pitch position is off because it is in the air. A candidate reception is the first frame
of a player's hold when, just before it, the ball was free (nobody in reach) for at least
free_before_s and moving at least min_ball_speed_mps (a pass or a loose ball), or another player
held it. A player taking back his own touch is a dribble, not a reception. Defaults are in
configs/base.yaml (receptions); the analyst confirms or rejects each candidate in the review screen,
so the finder leans toward recall.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from halfturn.utils import load_config

PEOPLE = ("player", "goalkeeper")


def fill_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear fill of runs of nan up to max_gap long, along axis 0 (column-wise)."""
    a = a.copy()
    n = len(a)
    isnan = np.isnan(a[:, 0])
    i = 0
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            if 0 < i and j < n and j - i <= max_gap:
                for k in range(i, j):
                    w = (k - i + 1) / (j - i + 1)
                    a[k] = (1 - w) * a[i - 1] + w * a[j]
            i = j
        else:
            i += 1
    return a


def ball_track(pos: pd.DataFrame, n_frames: int, max_gap: int, fps: float):
    """Per frame (1..n): ball pitch xy, ball box centre (x, y), ball speed m/s (median-smoothed)."""
    b = pos[pos.category == "ball"].sort_values(["frame", "box_h"]).drop_duplicates("frame", keep="last")
    pitch = np.full((n_frames, 2), np.nan)
    centre = np.full((n_frames, 2), np.nan)
    idx = b.frame.to_numpy() - 1
    pitch[idx] = b[["pitch_x", "pitch_y"]].to_numpy()
    centre[idx] = np.column_stack([b.box_x + b.box_w / 2, b.box_y + b.box_h / 2])
    pitch, centre = fill_gaps(pitch, max_gap), fill_gaps(centre, max_gap)
    step = np.r_[np.nan, np.linalg.norm(np.diff(pitch, axis=0), axis=1)] * fps
    speed = pd.Series(step).rolling(5, center=True, min_periods=2).median().to_numpy()
    return pitch, centre, speed


def holders(pos: pd.DataFrame, ball_pitch, ball_centre, cfg_r: dict) -> list:
    """Per frame: (track_id, distance) of the player holding the ball, or None."""
    n = len(ball_pitch)
    out = [None] * n
    people = pos[pos.category.isin(PEOPLE)]
    for frame, g in people.groupby("frame"):
        i = frame - 1
        if i >= n or np.isnan(ball_centre[i, 0]):
            continue
        d = np.hypot(g.pitch_x.to_numpy() - ball_pitch[i, 0], g.pitch_y.to_numpy() - ball_pitch[i, 1])
        bx, by = ball_centre[i]
        x, y, w, h = (g[c].to_numpy() for c in ("box_x", "box_y", "box_w", "box_h"))
        m = cfg_r["reach_box"] * w
        at_feet = (bx >= x - m) & (bx <= x + w + m) & (by >= y + 0.5 * h) & (by <= y + 1.15 * h)
        ok = (d <= cfg_r["reach_m"]) | at_feet
        if ok.any():
            k = np.where(ok)[0][np.argmin(np.where(ok, np.nan_to_num(d, nan=99.0), np.inf)[ok])]
            out[i] = (int(g.track_id.iloc[k]), float(d[k]) if np.isfinite(d[k]) else None)
    return out


def segments(hold: list, bridge: int = 1):
    """Runs of the same holder: (track_id, first_index, last_index); gaps up to `bridge` frames are joined."""
    segs = []
    for i, h in enumerate(hold):
        if h is None:
            continue
        t = h[0]
        if segs and segs[-1][0] == t and i - segs[-1][2] <= bridge + 1:
            segs[-1][2] = i
        else:
            segs.append([t, i, i])
    return [tuple(s) for s in segs]


def find_clip(pos: pd.DataFrame, cfg: dict, n_frames: int = 750) -> pd.DataFrame:
    r, fps = cfg["receptions"], cfg["gsr"]["fps"]
    ball_pitch, ball_centre, speed = ball_track(pos, n_frames, r["max_ball_gap_frames"], fps)
    hold = holders(pos, ball_pitch, ball_centre, r)
    segs = [s for s in segments(hold) if s[2] - s[1] + 1 >= r["min_contact_frames"]]
    people = pos[pos.category.isin(PEOPLE)].drop_duplicates("track_id").set_index("track_id")
    free_min = int(round(r["free_before_s"] * fps))
    rows, prev = [], None
    for t, a, b in segs:
        free = a - (prev[2] + 1) if prev else None          # frames since the last hold ended
        prev_t = prev[0] if prev else None
        spell = speed[max(a - (free or 0), 0):a] if free else np.array([])
        sp = float(np.nanmedian(spell)) if np.isfinite(spell).any() else float("nan")
        kind = None
        if prev is None:
            kind = "first_touch_seen" if a > free_min else None
        elif prev_t != t:
            kind = "pass_or_loose" if free >= free_min and sp >= r["min_ball_speed_mps"] else "handover"
            if free >= free_min and sp < r["min_ball_speed_mps"]:
                kind = "slow_loose"
        elif free >= int(round(1.0 * fps)) and sp >= r["min_ball_speed_mps"]:
            kind = "own_ball_back"        # e.g. a one-two: his pass came back
        if kind in ("pass_or_loose", "handover", "first_touch_seen", "own_ball_back"):
            p = people.loc[t] if t in people.index else None
            rows.append({"frame": a + 1, "track_id": t, "kind": kind, "hold_frames": b - a + 1,
                         "free_frames": free, "ball_speed_mps": round(sp, 2) if np.isfinite(sp) else None,
                         "from_track_id": prev_t,
                         "role": p.role if p is not None else None, "team": p.team if p is not None else None,
                         "jersey": p.jersey if p is not None else None,
                         "from_team": people.loc[prev_t].team if prev_t in people.index else None})
        prev = (t, a, b)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    merge = int(round(r["merge_s"] * fps))
    keep, last = [], {}
    for i, row in df.iterrows():
        if row.track_id in last and row.frame - last[row.track_id] <= merge:
            continue
        last[row.track_id] = row.frame
        keep.append(i)
    return df.loc[keep].reset_index(drop=True)


def find(cfg: dict | None = None) -> pd.DataFrame:
    from halfturn.db import connect
    cfg = cfg or load_config()
    con = connect(cfg)
    clips = [r[0] for r in con.execute("SELECT DISTINCT clip FROM positions ORDER BY clip").fetchall()]
    out = []
    for clip in clips:
        pos = con.execute("SELECT * FROM positions WHERE clip = ?", [clip]).df()
        n = int(pos.frame.max())
        df = find_clip(pos, cfg, n)
        if not df.empty:
            df.insert(0, "clip", clip)
            out.append(df)
    cand = pd.concat(out, ignore_index=True)
    cand.insert(0, "candidate_id", [f"{c}-{f:03d}-{t}" for c, f, t in zip(cand["clip"], cand["frame"], cand["track_id"])])
    con.execute("CREATE OR REPLACE TABLE candidates AS SELECT * FROM cand")
    con.close()
    print(f"{len(cand)} candidates in {cand["clip"].nunique()} clips "
          f"(median {cand.groupby("clip").size().median():.0f} a clip); by kind: {cand.kind.value_counts().to_dict()}")
    return cand


def review_clips(cfg: dict | None = None) -> list[str]:
    """The test clips Hafiz reviews for check 4: spread over the 3 matches, fixed by review_seed."""
    from halfturn.db import connect
    cfg = cfg or load_config()
    con = connect(cfg, read_only=True)
    c = con.execute("""SELECT clip, game_id FROM clips WHERE split = 'test'
                       AND clip IN (SELECT DISTINCT clip FROM positions) ORDER BY clip""").df()
    con.close()
    rng = np.random.default_rng(cfg["receptions"]["review_seed"])
    n = cfg["receptions"]["review_clips"]
    games = sorted(c.game_id.unique())
    per = {g: list(rng.permutation(c.loc[c.game_id == g, "clip"].to_numpy())) for g in games}
    picked, k = [], 0
    while len(picked) < n and any(per.values()):
        g = games[k % len(games)]
        if per[g]:
            picked.append(str(per[g].pop(0)))
        k += 1
    return sorted(picked)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("find")
    sub.add_parser("review-clips")
    args = ap.parse_args(argv)
    if args.cmd == "find":
        find()
    elif args.cmd == "review-clips":
        print(json.dumps(review_clips()))


if __name__ == "__main__":
    main()
