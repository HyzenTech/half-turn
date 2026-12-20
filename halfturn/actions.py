"""Action classifier step C1 (docs/classifier-plan.md): candidate windows from the GSR labels only.

    python -m halfturn.actions init     # own DuckDB: clips; test and validation positions copied from v1.1; train over HTTP
    python -m halfturn.actions find     # candidates for pass, shot, challenge, run on all 3 splits -> results/actions_candidates.md
    python -m halfturn.actions lift     # C2, after the Kaggle run: keypoints smoothed, both lifters -> lift/actions_pose3d.npz

The finder's guess only decides which windows Hafiz is shown (configs/base.yaml actions.pack); his label is
the class, and the guess never reaches the labelling page. Rules (actions.finder):
  - pass or shot: a player's hold of the ball ends and the ball is then out of everyone's reach for a few
    frames (a shot only one: a close shot reaches the keeper at once), moving fast. A shot guess when the kicker is near the goal his team attacks and the ball's path
    crosses that goal line near the goal (wider in clips built around a shot). The moment is the last frame
    of the hold.
    In clips built around a shot, a pass guess in the clip's shot span (actions.shot_clip_seconds) is
    also a shot guess, because the path rule misses shots in the air (their pitch position is wrong).
  - challenge: two opponents close together with the ball close to both, for a few frames. The moment is the
    frame they are closest; both players become candidates.
  - run: a player at speed for at least 1 s, the ball never near him and never held by him. The moment is the
    middle of the spell.
A window is 1.0 s before the moment to 0.6 s after; candidates whose window leaves the clip are dropped.
The v1.0 and v1.1 databases are only read.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn.receptions import ball_track, holders, segments
from halfturn.utils import REPO_ROOT, load_config

PRIORITY = ("shot", "challenge", "pass", "run")
PEOPLE = ("player", "goalkeeper")


def config() -> dict:
    """configs/base.yaml pointed at the classifier's own DuckDB file."""
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["duckdb"] = Path(cfg["actions"]["duckdb"]).expanduser()
    return cfg


def window_frames(cfg) -> tuple[int, int]:
    fps, w = cfg["gsr"]["fps"], cfg["actions"]["window_s"]
    return round(w["before"] * fps), round(w["after"] * fps)


# ---------- pure parts (tested) ----------

def track_speed(pos: pd.DataFrame, n_frames: int, fps: float) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per person track: (pitch xy per frame 1..n, smoothed speed m/s per frame); nan where unknown."""
    out = {}
    for t, g in pos[pos.category.isin(PEOPLE)].groupby("track_id"):
        xy = np.full((n_frames, 2), np.nan)
        g = g.drop_duplicates("frame")
        xy[g.frame.to_numpy() - 1] = g[["pitch_x", "pitch_y"]].to_numpy()
        s = pd.DataFrame(xy).interpolate(limit=5, limit_area="inside").rolling(9, center=True, min_periods=5).mean()
        sm = s.to_numpy()
        step = np.r_[np.nan, np.linalg.norm(np.diff(sm, axis=0), axis=1)] * fps
        speed = pd.Series(step).rolling(5, center=True, min_periods=3).median().to_numpy()
        out[int(t)] = (sm, speed)
    return out


def runs_of(mask: np.ndarray, min_len: int, bridge: int = 0) -> list[tuple[int, int]]:
    """(first, last) index of each run of True at least min_len long; gaps up to `bridge` are joined."""
    out = []
    for i in np.flatnonzero(mask):
        if out and i - out[-1][1] <= bridge + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b) for a, b in out if b - a + 1 >= min_len]


def path_crossing_y(p0, p1, goal_x: float) -> float | None:
    """Where the line from p0 through p1 meets x = goal_x, if it is moving toward it; else None."""
    dx = p1[0] - p0[0]
    if not np.isfinite(dx) or abs(dx) < 1e-6 or np.sign(dx) != np.sign(goal_x - p0[0]):
        return None
    return float(p0[1] + (goal_x - p0[0]) * (p1[1] - p0[1]) / dx)


def attacked_goal_x(team: str | None) -> float | None:
    """GSR: team "left" defends x < 0, so it attacks the goal at x = +52.5."""
    return {"left": 52.5, "right": -52.5}.get(team)


def releases(pos, ball_pitch, speed, hold, cfg_a, fps, shot_clip: bool) -> list[dict]:
    """Pass and shot candidates: the end of a hold followed by a fast free ball."""
    f = cfg_a["finder"]
    people = pos[pos.category.isin(PEOPLE)].drop_duplicates("track_id").set_index("track_id")
    segs = [s for s in segments(hold) if s[2] - s[1] + 1 >= 2]
    n = len(ball_pitch)
    out = []
    for k, (t, a, b) in enumerate(segs):
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        free = (nxt[1] - b - 1) if nxt else (n - b - 1)
        if free < min(f["release_free_frames"], f["shot_free_frames"]) or (nxt and nxt[0] == t):
            continue                                            # a dribble touch, not a release
        after = speed[b + 1:b + 1 + min(free, 10)]
        sp = float(np.nanmedian(after)) if np.isfinite(after).any() else float("nan")
        if not sp >= f["release_speed_mps"]:
            continue
        team = people.team.get(t) if t in people.index else None
        guess = "pass"
        gx = attacked_goal_x(team)
        p_end = ball_pitch[min(b + min(free, 10), n - 1)]
        if gx is not None and np.isfinite(ball_pitch[b]).all() and np.isfinite(p_end).all():
            dist = float(np.hypot(gx - ball_pitch[b, 0], ball_pitch[b, 1]))
            y = path_crossing_y(ball_pitch[b], p_end, gx)
            mouth = f["shot_clip_mouth_m"] if shot_clip else f["shot_mouth_m"]
            if y is not None and abs(y) <= mouth and dist <= f["shot_max_dist_m"]:
                guess = "shot"
        if guess == "pass" and free < f["release_free_frames"]:
            continue                                            # a close shot meets the keeper at once; a pass may not
        out.append({"moment": b + 1, "track_id": int(t), "guess": guess, "ball_speed_mps": round(sp, 1)})
    return out


def challenges(pos, ball_pitch, cfg_a) -> list[dict]:
    f = cfg_a["finder"]
    p = pos[pos.category.isin(PEOPLE) & pos.team.isin(["left", "right"])].dropna(subset=["pitch_x", "pitch_y"])
    close: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for frame, g in p.groupby("frame"):
        i = frame - 1
        if i >= len(ball_pitch) or not np.isfinite(ball_pitch[i]).all():
            continue
        L, R = g[g.team == "left"], g[g.team == "right"]
        if L.empty or R.empty:
            continue
        lx, rx = L[["pitch_x", "pitch_y"]].to_numpy(), R[["pitch_x", "pitch_y"]].to_numpy()
        d = np.linalg.norm(lx[:, None] - rx[None], axis=2)
        bl = np.linalg.norm(lx - ball_pitch[i], axis=1)
        br = np.linalg.norm(rx - ball_pitch[i], axis=1)
        for a, b in zip(*np.nonzero(d <= f["challenge_m"])):
            if bl[a] <= f["challenge_ball_m"] and br[b] <= f["challenge_ball_m"]:
                key = (int(L.track_id.iloc[a]), int(R.track_id.iloc[b]))
                close.setdefault(key, []).append((int(frame), float(d[a, b])))
    out = []
    for (ta, tb), fr in close.items():
        frames = np.array([x[0] for x in fr])
        mask = np.zeros(frames.max() + 1, bool)
        mask[frames] = True
        dist = dict(fr)
        for s, e in runs_of(mask, f["challenge_min_frames"], bridge=2):
            m = min((x for x in range(s, e + 1) if x in dist), key=lambda x: dist[x])
            out += [{"moment": m, "track_id": ta, "guess": "challenge"}, {"moment": m, "track_id": tb, "guess": "challenge"}]
    return out


def runs(tracks, ball_pitch, hold, cfg_a) -> list[dict]:
    f = cfg_a["finder"]
    held_by = {}
    for i, h in enumerate(hold):
        if h is not None:
            held_by.setdefault(h[0], set()).add(i)
    out = []
    for t, (xy, sp) in tracks.items():
        bd = np.linalg.norm(xy - ball_pitch, axis=1)
        fast = np.nan_to_num(sp, nan=0.0) >= f["run_speed_mps"]
        for s, e in runs_of(fast, f["run_min_frames"]):
            seg_bd = bd[s:e + 1]
            if np.nanmin(seg_bd, initial=np.inf) < f["run_ball_m"] or held_by.get(t, set()) & set(range(s, e + 1)):
                continue
            out.append({"moment": (s + e) // 2 + 1, "track_id": int(t), "guess": "run"})
    return out


def dedupe(c: pd.DataFrame, frames: int) -> pd.DataFrame:
    """One candidate per player within `frames` of a kept one; shot, then challenge, pass, run win."""
    if c.empty:
        return c
    c = c.assign(_p=c.guess.map(PRIORITY.index)).sort_values(["track_id", "_p", "moment"])
    keep, kept = [], {}
    for i, r in c.iterrows():
        if any(abs(r.moment - m) <= frames for m in kept.get(r.track_id, [])):
            continue
        kept.setdefault(r.track_id, []).append(r.moment)
        keep.append(i)
    return c.loc[keep].drop(columns="_p").sort_values(["moment", "track_id"]).reset_index(drop=True)


def shot_by_clip_time(c: pd.DataFrame, span_s, fps: float) -> pd.DataFrame:
    """Pass guesses whose moment falls in the clip's shot span (seconds) become shot guesses, marked by `why`."""
    c = c.copy()
    if "why" not in c:
        c["why"] = np.where(c.guess == "shot", "path", "")
    if span_s:
        t = c.moment / fps
        m = (c.guess == "pass") & (t >= span_s[0]) & (t <= span_s[1])
        c.loc[m, "guess"], c.loc[m, "why"] = "shot", "clip_time"
    return c


def find_clip(pos: pd.DataFrame, cfg: dict, n_frames: int = 750, shot_clip: bool = False) -> pd.DataFrame:
    a, r, fps = cfg["actions"], cfg["receptions"], cfg["gsr"]["fps"]
    ball_pitch, ball_centre, speed = ball_track(pos, n_frames, r["max_ball_gap_frames"], fps)
    hold = holders(pos, ball_pitch, ball_centre, r)
    tracks = track_speed(pos, n_frames, fps)
    c = pd.DataFrame(releases(pos, ball_pitch, speed, hold, a, fps, shot_clip) + challenges(pos, ball_pitch, a)
                     + runs(tracks, ball_pitch, hold, a), columns=["moment", "track_id", "guess", "ball_speed_mps"])
    before, after = window_frames(cfg)
    c = c[(c.moment - before >= 1) & (c.moment + after <= n_frames)]
    c = dedupe(c, a["finder"]["dedupe_frames"])
    if c.empty:
        return c
    who = pos[pos.category.isin(PEOPLE)].drop_duplicates("track_id").set_index("track_id")
    c["team"] = c.track_id.map(who.team)
    c["role"] = c.track_id.map(who.role)
    return c


# ---------- runs over the data ----------

def init(cfg=None):
    from halfturn import db, v11
    cfg = cfg or config()
    src = v11.config()["paths"]["duckdb"]
    con = db.connect(cfg)
    con.execute(f"ATTACH '{src}' AS v11 (READ_ONLY)")
    con.execute("CREATE TABLE IF NOT EXISTS positions AS SELECT * FROM v11.positions")
    n = con.execute("SELECT count(DISTINCT clip), count(*) FROM positions").fetchone()
    con.execute("DETACH v11")
    con.close()
    print(f"positions copied from v1.1 (test and validation): {n[0]} clips, {n[1]} rows")
    db.load("train", cfg)        # train-split labels, read for the first time (labels only, over HTTP)


def find(cfg=None) -> pd.DataFrame:
    from halfturn.db import connect
    cfg = cfg or config()
    con = connect(cfg)
    clips = con.execute("""SELECT c.clip, c.split, c.game_id, c.action_class FROM clips c
                           WHERE c.clip IN (SELECT DISTINCT clip FROM positions) ORDER BY c.clip""").df()
    shot_events = set(cfg["actions"]["shot_events"])
    out = []
    for r in clips.itertuples():
        pos = con.execute("SELECT * FROM positions WHERE clip = ?", [r.clip]).df()
        df = find_clip(pos, cfg, int(pos.frame.max()), r.action_class in shot_events)
        if not df.empty:
            df = shot_by_clip_time(df, cfg["actions"]["shot_clip_seconds"].get(r.action_class), cfg["gsr"]["fps"])
            out.append(df.assign(clip=r.clip, split=r.split, game_id=int(r.game_id), action_class=r.action_class))
    cand = pd.concat(out, ignore_index=True)
    cand.insert(0, "candidate_id", [f"{c}-{m:03d}-{t}" for c, m, t in zip(cand["clip"], cand["moment"], cand["track_id"])])
    con.execute("CREATE OR REPLACE TABLE action_candidates AS SELECT * FROM cand")
    con.close()
    report(cand, clips, cfg)
    return cand


def report(cand: pd.DataFrame, clips: pd.DataFrame, cfg: dict):
    shot_events = cfg["actions"]["shot_events"]
    L = ["# Action classifier: candidate windows (step C1)", "",
         "`python -m halfturn.actions find`, from the GSR labels only (rules in configs/base.yaml actions.finder). "
         "A candidate is a player and a moment; its window is 1.0 s before to 0.6 s after. **The finder's guess only "
         "decides which windows Hafiz is shown; his label is the class.** Nothing here has been checked by eye yet.", "",
         f"Clips: {len(clips)} ({', '.join(f'{s} {n}' for s, n in clips.groupby('split').size().items())}).", "",
         "## By guess and split", "",
         "| guess | " + " | ".join(cfg["actions"]["splits"]) + " | all |", "|---|" + "---:|" * (len(cfg["actions"]["splits"]) + 1)]
    for g in PRIORITY:
        c = cand[cand.guess == g]
        L.append(f"| {g} | " + " | ".join(str(int((c.split == s).sum())) for s in cfg["actions"]["splits"]) + f" | {len(c)} |")
    L += ["", "## By match", "", "| split | game | clips | shot | challenge | pass | run |", "|---|---:|---:|---:|---:|---:|---:|"]
    for (s, gm), c in cand.groupby(["split", "game_id"]):
        nclips = int(((clips.split == s) & (clips.game_id == gm)).sum())
        L.append(f"| {s} | {gm} | {nclips} | " + " | ".join(str(int((c.guess == g).sum())) for g in PRIORITY) + " |")
    sc = clips[clips.action_class.isin(shot_events)]
    found = cand[(cand.guess == "shot")]
    in_shot = found[found.action_class.isin(shot_events)]
    L += ["", "## Shots", "",
          f"Clips built around a shot ({', '.join(shot_events)}): {len(sc)}. Shot guesses: {len(found)}, of which "
          f"{len(in_shot)} in those clips, covering {in_shot['clip'].nunique()} of the {len(sc)}; "
          f"{len(found) - len(in_shot)} in other clips. By rule: {int((found.why == 'path').sum())} because the ball's path "
          f"heads at the goal, {int((found.why == 'clip_time').sum())} because a pass guess falls in a shot clip's middle "
          "seconds (actions.shot_clip_seconds). Many of the second kind will not be shots; Hafiz's label decides.", "",
          "| split | shot clips | with a shot guess | shot guesses |", "|---|---:|---:|---:|"]
    for s in cfg["actions"]["splits"]:
        n_sc = int((sc.split == s).sum())
        g = in_shot[in_shot.split == s]
        L.append(f"| {s} | {n_sc} | {g['clip'].nunique()} | {int((found.split == s).sum())} |")
    L.append("")
    (REPO_ROOT / "results" / "actions_candidates.md").write_text("\n".join(L))
    print("\n".join(L))


def lift(cfg=None):
    """Step C2, after the Kaggle run: the pack's windows -> table candidates (for the shared pose code), Kaggle
    keypoints -> table pose2d (raw and smoothed), both lifters on the CPU -> <data>/lift/actions_pose3d.npz.
    No camera and no body shape: the classifier uses root-relative joints only."""
    import json
    from halfturn import orient, smooth
    from halfturn.db import connect
    from halfturn.notebook_actions import RUN
    from halfturn.pack_actions import out_dir
    cfg = cfg or config()
    key = pd.DataFrame(json.loads((out_dir(cfg) / "key.json").read_text()))[["candidate_id"]]
    con = connect(cfg)
    con.execute("""CREATE OR REPLACE TABLE candidates AS SELECT candidate_id, clip, moment AS frame, track_id, team
                   FROM action_candidates WHERE candidate_id IN (SELECT candidate_id FROM key)""")
    n = con.execute("SELECT count(*) FROM candidates").fetchone()[0]
    con.close()
    print(f"candidates (the pack's windows): {n}")
    smooth.load(cfg, run=RUN, extra_runs=[r for r in ("actions_topup",)
                                          if (cfg["paths"]["kaggle_out"] / r / "pose2d").exists()])
    orient.gsr_lift(cfg, tag="actions", cameras=False, shapes=False)
    d = np.load(cfg["paths"]["data"] / "lift" / "actions_pose3d.npz", allow_pickle=True)   # our own file
    got = len(np.unique(d["candidate_id"]))
    print(f"lifted: {got} of {n} windows ({len(d['frame'])} frames); the rest had a joint missing for too long")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("init", "find", "lift"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    {"init": init, "find": find, "lift": lift}[a.cmd]()


if __name__ == "__main__":
    main()
