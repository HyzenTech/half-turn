"""Phase 4: the per-team report (Q1 to Q5), in Opposition Scout's board style.

    python -m halfturn.report halves     # once: each clip's half from its label file (read over HTTP, a few KB each)
    python -m halfturn.report build      # v1.1 receptions -> build/reports/*.html (git-ignored: derived from SoccerNet)

A team is a club across one match. SoccerNet GSR names teams "left" and "right" by the side of the camera
view, and the sides swap at half-time, so club A is "left" in the first half and "right" in the second.
Clubs have no names in the labels.

Receptions are the v1.1 finder's candidates with a VideoPose3D angle (the main lifter), read 0.32 s after
the ball comes within reach. They are not confirmed by an analyst (check 4: recall 100%, precision 56%).
Body shape: angle between the body facing and the line to the goal attacked; open under 60 degrees,
half-turned 60 to 120, closed over 120. Pressure: distance to the nearest opponent at the read frame.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from halfturn.utils import load_config

REPO = Path(__file__).resolve().parents[1]
LOW_N = 8                                    # plan default: greyed under 8 receptions
SHAPES = ["open", "half", "closed"]
ZONES = ["defensive third", "middle third", "attacking third"]
PRESSURE = ["under 3 m", "3 to 6 m", "over 6 m"]


def v11_cfg():
    from halfturn.v11 import config
    return config()


def halves_path(cfg) -> Path:
    return cfg["paths"]["data"] / "gsr" / "clip_halves.json"


def parse_half(game_time_start: str) -> int:
    m = re.match(r"\s*(\d)\s*-", game_time_start or "")
    if not m:
        raise ValueError(f"no half in {game_time_start!r}")
    return int(m.group(1))


def fetch_halves(splits=("test", "validation")) -> dict:
    """Each clip's half and start time; reads only the start of each label file (info comes first)."""
    from halfturn.remote_zip import open_remote_zip
    cfg = load_config()
    out = {}
    for split in splits:
        z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"][split])
        for n in sorted(x for x in z.namelist() if x.endswith("Labels-GameState.json")):
            with z.open(n) as f:
                head = f.read(4000).decode("utf-8", "ignore")
            clip = n.split("/")[-2]
            t = re.search(r'"game_time_start"\s*:\s*"([^"]+)"', head).group(1)
            out[clip] = {"split": split, "half": parse_half(t), "game_time_start": t}
    return out


def club(team: str, half: int) -> str:
    """Club A is the team on the left of the camera view in the first half."""
    return "A" if (team == "left") == (half == 1) else "B"


def attack_frame(team: str, x: float, y: float, facing_deg: float):
    """Pitch position and facing turned so the team attacks toward +x (team left already does)."""
    if team == "left":
        return x, y, facing_deg
    return -x, -y, (facing_deg + 360.0) % 360.0 - 180.0 if facing_deg is not None else None


def zone(x_att: float) -> str:
    return ZONES[0] if x_att < -17.5 else ZONES[2] if x_att > 17.5 else ZONES[1]


def pressure_band(d: float) -> str | None:
    if d is None or not np.isfinite(d):
        return None
    return PRESSURE[0] if d < 3 else PRESSURE[1] if d <= 6 else PRESSURE[2]


def receptions(cfg=None) -> pd.DataFrame:
    cfg = cfg or v11_cfg()
    halves = json.loads(halves_path(cfg).read_text())
    con = duckdb.connect(str(cfg["paths"]["duckdb"]), read_only=True)
    r = con.sql("""
        select r.candidate_id, r.clip, r.frame, r.read_frame, r.team, r.kind, r.pitch_x, r.pitch_y,
               r.facing_vp, r.to_goal_vp, r.shape_vp, r.shape_2d, r.turning, c.track_id, c.jersey, c.role,
               k.game_id, k.split,
               (select min(sqrt((p.pitch_x - r.pitch_x)^2 + (p.pitch_y - r.pitch_y)^2)) from positions p
                 where p.clip = r.clip and p.frame = r.read_frame and p.team is not null and p.team <> r.team
                   and p.category in ('player', 'goalkeeper')) as opp_m
        from receptions_shape r join candidates c using (candidate_id) join clips k on k.clip = r.clip
        where r.shape_vp is not null
    """).df()
    con.close()
    r["half"] = [halves[c]["half"] for c in r["clip"]]
    r["game_time_start"] = [halves[c]["game_time_start"] for c in r["clip"]]
    r["club"] = [club(t, h) for t, h in zip(r.team, r["half"])]
    att = [attack_frame(t, x, y, f) for t, x, y, f in zip(r.team, r.pitch_x, r.pitch_y, r.facing_vp)]
    r["x_att"], r["y_att"], r["facing_att"] = zip(*att)
    r["zone"] = [zone(x) for x in r.x_att]
    r["pressure"] = [pressure_band(d) for d in r.opp_m]
    r["player"] = [f"#{j}" if isinstance(j, str) and j.strip() else f"track {t} (no number)"
                   for j, t in zip(r.jersey, r.track_id)]
    return r


H36M_L, H36M_R = (4, 11), (1, 14)          # left hip and shoulder, right hip and shoulder (H36M order)


def skeleton_pitch(X: np.ndarray, facing_deg: float) -> np.ndarray:
    """VideoPose3D joints (17,3; x right, y down, z away, root-relative) -> pitch-like frame (x, y, up),
    turned about the vertical so the skeleton's own facing equals facing_deg (the tool's pitch angle)."""
    X = np.asarray(X, float)
    H = np.stack([X[:, 0], X[:, 2], -X[:, 1]], 1)          # (x, z, up): right-handed, up = -y
    across = (H[H36M_L[0]] + H[H36M_L[1]] - H[H36M_R[0]] - H[H36M_R[1]])[:2]
    fwd = np.array([across[1], -across[0]])                # facing the camera: left side at +x, forward -z
    rot = np.radians(facing_deg) - np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(rot), np.sin(rot)
    out = H.copy()
    out[:, 0], out[:, 1] = c * H[:, 0] - s * H[:, 1], s * H[:, 0] + c * H[:, 1]
    return out


def skeletons(cfg, tag: str = "gsr_v11") -> dict:
    with np.load(cfg["paths"]["data"] / "lift" / f"{tag}_pose3d.npz", allow_pickle=True) as z:
        cid, fr, vp = z["candidate_id"], z["frame"], z["vp"]
    return {(str(c), int(f)): i for i, (c, f) in enumerate(zip(cid, fr))}, vp


def shares(df: pd.DataFrame) -> dict:
    n = len(df)
    c = df.shape_vp.value_counts()
    return {"n": int(n), "low": bool(n < LOW_N), **{s: (float(c.get(s, 0) / n) if n else None) for s in SHAPES},
            "counts": {s: int(c.get(s, 0)) for s in SHAPES}}


def view(t: pd.DataFrame, mask, kind: str, key: str, label: str) -> dict:
    """Q1 to Q3 for one view of a club's receptions (the whole club, one player or one clip)."""
    sub = t[mask]
    two_d = sub.shape_2d.value_counts()
    return {"key": key, "kind": kind, "label": label, "ids": [int(i) for i in np.flatnonzero(np.asarray(mask))],
            "clips": int(sub["clip"].nunique()), "q1": shares(sub),
            "q2": [{"label": z, **shares(sub[sub.zone == z])} for z in ZONES],
            "q3": [{"label": p, **shares(sub[sub.pressure == p])} for p in PRESSURE],
            "shape_2d": {s: int(two_d.get(s, 0)) for s in SHAPES}}


def clip_label(row) -> str:
    """row: one reception as a Series (row.clip would be pandas' clip method, so use row["clip"])."""
    t = str(row["game_time_start"]).split("-", 1)[-1].strip()
    return f"{row['clip']} ({'first' if row['half'] == 1 else 'second'} half, {t})"


def team_data(r: pd.DataFrame, game_id: int, club_id: str, skel=None) -> dict:
    t = r[(r.game_id == game_id) & (r.club == club_id)].sort_values(["clip", "frame"]).reset_index(drop=True)
    q5 = sorted(({"player": p, **shares(g)} for p, g in t.groupby("player")),
                key=lambda d: (d["low"], -(d["open"] or 0), -d["n"]))
    views = [view(t, np.ones(len(t), bool), "club", "club", f"Whole club ({len(t)} receptions)")]
    for p in sorted(t.player.unique(), key=lambda p: (-(t.player == p).sum(), p)):
        views.append(view(t, (t.player == p).to_numpy(), "player", "p:" + p, p))
    for c, g in t.groupby("clip", sort=True):
        views.append(view(t, (t["clip"] == c).to_numpy(), "clip", "c:" + c, clip_label(g.iloc[0])))
    for v in views:
        v["lines"] = summary_lines(v, q5)
    pts = [{"id": row.candidate_id, "x": round(row.x_att, 2), "y": round(row.y_att, 2),
            "facing": round(row.facing_att, 1), "shape": row.shape_vp, "player": row.player,
            "clip": row.clip, "half": int(row.half), "zone": row.zone, "pressure": row.pressure,
            "opp_m": None if pd.isna(row.opp_m) else round(float(row.opp_m), 1),
            "to_goal": round(float(row.to_goal_vp), 0), "shape_2d": row.shape_2d, "turning": bool(row.turning)}
           for row in t.itertuples()]
    if skel is not None:
        idx, vp = skel
        for p, row in zip(pts, t.itertuples()):
            i = idx.get((row.candidate_id, int(row.read_frame)))
            p["skel"] = None if i is None else np.round(skeleton_pitch(vp[i], row.facing_att), 3).tolist()
    club_v = views[0]
    return {"game_id": int(game_id), "club": club_id, "split": t.split.iloc[0], "clips": int(t["clip"].nunique()),
            "halves": sorted(int(h) for h in t["half"].unique()), "q1": club_v["q1"], "q2": club_v["q2"],
            "q3": club_v["q3"], "q5": q5, "points": pts, "shape_2d": club_v["shape_2d"], "views": views}


def summary_lines(v: dict, q5: list[dict]) -> list[str]:
    """The five 'In short' lines for one view (Q5 always compares the whole club)."""
    q1 = v["q1"]
    if q1["n"] == 0:
        return ["No receptions in this view."] * 5
    big = [z for z in v["q2"] if not z["low"]]
    worst = max(big, key=lambda z: z["closed"]) if big else None
    pr = {p["label"]: p for p in v["q3"]}
    close, far = pr["under 3 m"], pr["over 6 m"]
    lines = [f"Received open {q1['open']:.0%}, half-turned {q1['half']:.0%}, closed {q1['closed']:.0%} "
             f"({q1['n']} receptions{', under ' + str(LOW_N) + ': too few to trust' if q1['low'] else ''})."]
    lines.append(f"Most often closed in the {worst['label']} ({worst['closed']:.0%} of {worst['n']})."
                 if worst else "Too few receptions in each third to compare.")
    if not close["low"] and not far["low"]:
        lines.append(f"Under pressure (opponent under 3 m) closed {close['closed']:.0%} of {close['n']}, "
                     f"against {far['closed']:.0%} of {far['n']} with more than 6 m.")
    else:
        lines.append("Too few receptions under close pressure to compare.")
    lines.append("Pick any reception to see it on the pitch and turn its 3D skeleton.")
    ok = [p for p in q5 if not p["low"]]
    if v["kind"] == "player":
        me = next(p for p in q5 if p["player"] == v["label"])
        lines.append(f"{v['label']} has {me['n']} receptions, under {LOW_N}: too few to rank against teammates."
                     if me["low"] else
                     f"{v['label']} ranks {ok.index(me) + 1} of the {len(ok)} players with {LOW_N} or more by open share.")
    else:
        lines.append(f"{len(ok)} of {len(q5)} players have {LOW_N} or more receptions in the club's clips; the rest are greyed."
                     + (f" Most open of those: {ok[0]['player']} ({ok[0]['open']:.0%} of {ok[0]['n']})." if ok else ""))
    return lines


def build_all(cfg=None) -> list[dict]:
    cfg = cfg or v11_cfg()
    r = receptions(cfg)
    sk = skeletons(cfg)
    return [team_data(r, g, c, sk) for g in sorted(r.game_id.unique()) for c in ("A", "B")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["halves", "data", "build"])
    a = ap.parse_args(argv)
    cfg = v11_cfg()
    if a.cmd == "halves":
        h = fetch_halves()
        halves_path(cfg).write_text(json.dumps(h, indent=1))
        print(f"wrote {halves_path(cfg)}: {len(h)} clips, half 1: {sum(v['half'] == 1 for v in h.values())}")
    elif a.cmd == "data":
        for d in build_all(cfg):
            q = d["q1"]
            print(f"game {d['game_id']} club {d['club']} ({d['split']}, {d['clips']} clips, halves {d['halves']}): "
                  f"n {q['n']}, open {q['open']:.0%} half {q['half']:.0%} closed {q['closed']:.0%}; "
                  f"players {len(d['q5'])}, of them {sum(not p['low'] for p in d['q5'])} with 8 or more")
    else:
        from halfturn.report_page import write_reports
        write_reports(build_all(cfg), cfg)


if __name__ == "__main__":
    main()
