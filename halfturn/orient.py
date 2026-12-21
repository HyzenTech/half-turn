"""Body facing on the pitch and body shape at the reception (Phase 2).

    python -m halfturn.orient cameras     # GSR test clips: per-frame camera from the label homography -> table cameras
    python -m halfturn.orient lift        # both lifters on every candidate window -> table facing (and receptions_shape)
    python -m halfturn.orient synthetic   # the same pipeline on the synthetic set -> table synthetic_facing (check 2)

Methods, all giving a facing angle in the pitch frame (degrees counter-clockwise from +x; see
halfturn.camera for the frame):
- mb, vp: the MotionBERT-Lite and VideoPose3D skeletons (halfturn.lift), rotated from the virtual
  camera aimed at the player into the real camera, then into the pitch frame; facing = perpendicular
  to the hip and shoulder lines, averaged (halfturn.synth_geometry.facing_deg, as the synthetic truth).
- 2d: the plan's baseline. The two shoulders' pixels are projected onto the horizontal plane at
  shoulder height; facing = perpendicular to that line (left minus right, crossed with up). RTMPose
  labels left and right, which settles front from back.
- 2d_hs: the same with the hips (on their own plane) averaged in, as a stronger 2D variant.

Body shape: angle between facing and the line from the player to the opponent's goal centre;
open under 60, half-turned 60 to 120, closed over 120 (configs/base.yaml body_shape).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn import camera as cam
from halfturn.smooth import smooth_track
from halfturn.synth_geometry import _forward, facing_deg, wrap_deg
from halfturn.utils import REPO_ROOT, load_config

METHODS = ["mb", "vp", "2d", "2d_hs"]
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12       # COCO


# ---------- pure functions (tested) ----------

def fill_gaps(xy):
    """(T, J, 2) with nan -> linear interpolation inside, edges held; joints never seen stay nan."""
    out = np.array(xy, float)
    T = len(out)
    t = np.arange(T)
    for j in range(out.shape[1]):
        ok = np.isfinite(out[:, j, 0])
        if ok.any() and not ok.all():
            for c in range(2):
                out[:, j, c] = np.interp(t, t[ok], out[ok, j, c])
    return out


def prepare_2d(kpts, score, s_cfg):
    """Raw RTMPose window (T,17,2), (T,17) -> smoothed, gap-filled keypoints for the lifters and the 2D baseline."""
    sm, _ = smooth_track(kpts, score, s_cfg["half_window"], s_cfg["min_score"], s_cfg["min_support"])
    out = fill_gaps(sm)
    bad = ~np.isfinite(out)
    out[bad] = np.asarray(kpts, float)[bad]
    return fill_gaps(out)


def facing_3d(X_v, K, R, pelvis_uv):
    """(17,3) lifter output in its virtual camera -> facing in the pitch frame (deg)."""
    Rv = cam.look_at_rotation(K, pelvis_uv)
    Xw = (R.T @ Rv @ np.asarray(X_v, float).T).T
    return float(facing_deg(Xw)[0])


def facing_2d(K, R, t, k2d, shoulder_z, hip_z):
    """(17,2) COCO px -> (shoulders-only facing, hips-and-shoulders facing), deg, pitch frame."""
    ls, rs = cam.pixel_to_plane(K, R, t, k2d[[L_SH, R_SH]], shoulder_z)
    lh, rh = cam.pixel_to_plane(K, R, t, k2d[[L_HIP, R_HIP]], hip_z)
    fs, fh = _forward(ls, rs), _forward(lh, rh)
    ang = lambda v: float(np.degrees(np.arctan2(v[1], v[0])))
    return ang(fs), ang(fs + fh)


def circular_mean_deg(a):
    a = np.radians(np.asarray(a, float))
    a = a[np.isfinite(a)]
    if not len(a):
        return float("nan")
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))


def goal_direction_deg(team, x, y, goal_x):
    """Direction from the player (pitch frame) to the centre of the goal his team attacks."""
    gx = goal_x if team == "left" else -goal_x
    return float(np.degrees(np.arctan2(0.0 - y, gx - x)))


def body_shape(angle_to_goal, open_max=60.0, closed_min=120.0):
    a = abs(float(wrap_deg(angle_to_goal)))
    if not np.isfinite(a):
        return None
    return "open" if a < open_max else "closed" if a > closed_min else "half"


# ---------- lifting (pose environment, in a subprocess) ----------

def run_lifters(cfg, seq, kpts, score, box, tag):
    m = cfg["paths"]["models"]
    work = cfg["paths"]["data"] / "lift"
    work.mkdir(parents=True, exist_ok=True)
    inp, out = work / f"{tag}_input.npz", work / f"{tag}_output.npz"
    np.savez_compressed(inp, seq=np.asarray(seq), kpts=np.asarray(kpts, np.float32),
                        score=np.asarray(score, np.float32), box=np.asarray(box, np.float32))
    py = cfg["paths"].get("pose_python") or m / "poseenv/bin/python"     # check 5 points this at the GPU env
    cmd = [str(py), "-W", "ignore", "-m", "halfturn.lift", "--inp", str(inp), "--out", str(out),
           "--mmpose-root", str(m / "mmpose"), "--motionbert-root", str(m / "MotionBERT"),
           "--motionbert-ckpt", str(m / "ckpt/motionbert_lite.bin"),
           "--videopose-ckpt", str(m / "ckpt/videopose3d_243_cpn_ft.pth")]
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Loads checkpoint" not in l)[-600:])
    if r.returncode:
        raise RuntimeError("lifting failed")
    d = np.load(out)
    return d["mb"], d["vp"]


def facings_for_rows(rows: pd.DataFrame, k2d, mb, vp, cameras, cfg):
    """Per row (clip, frame): facing by each method. cameras: {(clip, frame): (K, R, t)}."""
    o = cfg["orient"]
    res = {m: np.full(len(rows), np.nan) for m in METHODS}
    for i, (clip, frame) in enumerate(zip(rows["clip"], rows["frame"])):
        c = cameras.get((clip, int(frame)))
        if c is None:
            continue
        K, R, t = c
        k = k2d[i]
        pelvis = (k[L_HIP] + k[R_HIP]) / 2
        res["mb"][i] = facing_3d(mb[i], K, R, pelvis)
        res["vp"][i] = facing_3d(vp[i], K, R, pelvis)
        res["2d"][i], res["2d_hs"][i] = facing_2d(K, R, t, k, o["shoulder_height_m"], o["hip_height_m"])
    return res


# ---------- GSR ----------

def gsr_cameras(cfg=None, zips=None):
    """zips: {split: ZipFile} to read the label files from (check 5's local clip); default over HTTP."""
    from halfturn import gsr
    from halfturn.db import connect
    from halfturn.remote_zip import open_remote_zip
    cfg = cfg or load_config()
    W, H = cfg["gsr"]["image_size"]
    con = connect(cfg)
    clips = con.execute("""SELECT DISTINCT k.clip, c.split FROM candidates k JOIN clips c USING (clip)
                           ORDER BY 1""").fetchall()
    zips = dict(zips or {})
    rows = []
    for clip, split in clips:
        if split not in zips:
            zips[split] = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"][split])
        labels = json.loads(zips[split].read(f"{clip}/Labels-GameState.json"))
        for a in labels["annotations"]:              # into the pitch frame used here (y toward the far side)
            if a.get("bbox_pitch_raw"):
                a["bbox_pitch_raw"]["y_bottom_middle"] = -a["bbox_pitch_raw"]["y_bottom_middle"]
        fo = {im["image_id"]: i + 1 for i, im in enumerate(labels["images"])}
        hs = gsr.frame_homographies(labels, cfg["gsr"]["min_ground_points"])
        Hf = {fo[k]: v[0] for k, v in hs.items() if v[1] <= cfg["gsr"]["homography_ok_m"]}
        for f, (K, R, t, f_raw) in cam.clip_cameras(Hf, W, H, cfg["orient"]["focal_half_window"]).items():
            C = cam.camera_centre(R, t)
            rows.append({"clip": clip, "frame": f, "focal_px": K[0, 0], "focal_raw_px": f_raw,
                         **{f"r{i}{j}": R[i, j] for i in range(3) for j in range(3)},
                         "t0": t[0], "t1": t[1], "t2": t[2], "cam_x": C[0], "cam_y": C[1], "cam_z": C[2],
                         "homography_err_m": hs[[k for k, v in fo.items() if v == f][0]][1]})
        print(clip, sum(1 for r in rows if r["clip"] == clip), "frames", flush=True)
    df = pd.DataFrame(rows)
    con.execute("CREATE OR REPLACE TABLE cameras AS SELECT * FROM df")
    s = con.execute("""SELECT count(*), median(cam_z), median(focal_px),
                       median(sd_x), median(sd_z) FROM cameras,
                       (SELECT clip c2, stddev(cam_x) sd_x, stddev(cam_z) sd_z FROM cameras GROUP BY clip) s
                       WHERE s.c2 = cameras.clip""").fetchone()
    con.close()
    print(f"cameras: {s[0]} frames; camera height median {s[1]:.1f} m; focal median {s[2]:.0f} px; "
          f"within-clip spread of the camera position (sd) median x {s[3]:.2f} m, z {s[4]:.2f} m")


def load_cameras(con) -> dict:
    df = con.execute("SELECT * FROM cameras").df()
    out = {}
    for r in df.itertuples(index=False):
        K = np.array([[r.focal_px, 0, 960.0], [0, r.focal_px, 540.0], [0, 0, 1.0]])
        R = np.array([[getattr(r, f"r{i}{j}") for j in range(3)] for i in range(3)])
        out[(r.clip, int(r.frame))] = (K, R, np.array([r.t0, r.t1, r.t2]))
    return out


def gsr_lift(cfg=None, tag="gsr", cameras=True, shapes=True):
    """Both lifters on every candidate window (table pose2d) -> table facing, then receptions_shape.
    tag names the lifter's work files in <data>/lift (v1.0: gsr; v1.1: gsr_v11). The action classifier
    (tag actions) needs only the root-relative 3D joints: cameras=False leaves the facings empty and
    shapes=False skips receptions_shape."""
    from halfturn.db import connect
    cfg = cfg or load_config()
    con = connect(cfg)
    p = con.execute("""SELECT p.candidate_id, p.clip, p.frame, p.joint, p.x, p.y, p.score,
                              q.box_x, q.box_y, q.box_w, q.box_h
                       FROM pose2d p JOIN candidates k USING (candidate_id)
                       LEFT JOIN positions q ON q.clip = k.clip AND q.frame = p.frame AND q.track_id = k.track_id
                       ORDER BY p.candidate_id, p.frame, p.joint""").df()
    seq, rows, k2d, sc, bx = [], [], [], [], []
    for n, (cid, g) in enumerate(p.groupby("candidate_id", sort=True)):
        T = g.frame.nunique()
        xy = g[["x", "y"]].to_numpy(float).reshape(T, 17, 2)
        s = g["score"].to_numpy(float).reshape(T, 17)
        b = g.groupby("frame")[["box_x", "box_y", "box_w", "box_h"]].first().to_numpy(float)
        b = np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]
        b = pd.DataFrame(b).interpolate(limit_direction="both").to_numpy()       # frames without a box
        k = prepare_2d(xy, s, cfg["pose2d_smoothing"])
        if not np.isfinite(k).all():
            continue
        frames = np.sort(g.frame.unique())
        seq += [n] * T
        rows += [(cid, g["clip"].iloc[0], int(f)) for f in frames]
        k2d.append(k); sc.append(s); bx.append(b)
    rows = pd.DataFrame(rows, columns=["candidate_id", "clip", "frame"])
    k2d, sc, bx = np.concatenate(k2d), np.concatenate(sc), np.concatenate(bx)
    mb, vp = run_lifters(cfg, seq, k2d, sc, bx, tag)
    res = facings_for_rows(rows, k2d, mb, vp, load_cameras(con) if cameras else {}, cfg)
    for m in METHODS:
        rows[f"facing_{m}"] = res[m]
    con.execute("CREATE OR REPLACE TABLE facing AS SELECT * FROM rows")
    np.savez_compressed(cfg["paths"]["data"] / "lift" / f"{tag}_pose3d.npz", candidate_id=rows.candidate_id.to_numpy(),
                        frame=rows.frame.to_numpy(), k2d=k2d.astype(np.float32), mb=mb, vp=vp)
    if shapes:
        reception_shapes(con, cfg)
    con.close()


def reception_shapes(con, cfg):
    """One row per candidate: facing by each method at the reading frame, angle to goal, body shape.

    The reading frame is the in-reach frame plus orient.read_delay_s: 0 in v1.0, contact.delay_s in v1.1
    (halfturn.v11). Also the main lifter's turn over contact.turning_span_frames up to it and the flag.
    """
    from halfturn.contact import is_turning, reading_frame, turn_deg
    o, bs = cfg["orient"], cfg["body_shape"]
    lo, hi = o["touch_frames"]
    ct = cfg["contact"]
    f = con.execute("SELECT * FROM facing").df()
    fac = {cid: g.sort_values("frame") for cid, g in f.groupby("candidate_id")}
    c = con.execute("""SELECT k.candidate_id, k.clip, k.frame, k.track_id, k.team, k.role, k.kind
                       FROM candidates k""").df()
    pos = con.execute("""SELECT q.clip, q.frame, q.track_id, q.pitch_x, q.pitch_y FROM positions q
                         WHERE q.category IN ('player', 'goalkeeper')""").df().set_index(["clip", "frame", "track_id"])
    out = []
    for r in c.itertuples(index=False):
        t = reading_frame(r.frame, cfg["gsr"]["fps"], o.get("read_delay_s", 0.0))
        key = (r.clip, t, r.track_id) if (r.clip, t, r.track_id) in pos.index else (r.clip, r.frame, r.track_id)
        px, py = pos.loc[key, ["pitch_x", "pitch_y"]] if key in pos.index else (np.nan, np.nan)
        g = fac.get(r.candidate_id, f.iloc[:0])
        g = g[(g.frame >= t + lo) & (g.frame <= t + hi)]
        x, y = cam.to_pitch(px, py, "gsr")
        row = {"candidate_id": r.candidate_id, "clip": r.clip, "frame": r.frame, "read_frame": t, "team": r.team,
               "kind": r.kind, "pitch_x": float(x), "pitch_y": float(y)}
        goal = goal_direction_deg(r.team, float(x), float(y), o["goal_x_m"]) if r.team in ("left", "right") else np.nan
        row["goal_dir_deg"] = goal
        for m in METHODS:
            a = circular_mean_deg(g[f"facing_{m}"]) if len(g) else np.nan
            row[f"facing_{m}"] = a
            to_goal = float(wrap_deg(a - goal)) if np.isfinite(a) and np.isfinite(goal) else np.nan
            row[f"to_goal_{m}"] = to_goal
            row[f"shape_{m}"] = body_shape(to_goal, bs["open_below_deg"], bs["closed_above_deg"]) if np.isfinite(to_goal) else None
        w = fac.get(r.candidate_id)
        main = f"facing_{o['main_lifter']}"
        turn = turn_deg(w.frame, w[main], t, ct["turning_span_frames"], (lo, hi)) if w is not None else np.nan
        row["turn_deg"], row["turning"] = turn, is_turning(turn, ct["turning_deg"])
        out.append(row)
    df = pd.DataFrame(out)
    con.execute("CREATE OR REPLACE TABLE receptions_shape AS SELECT * FROM df")
    print(f"receptions_shape: {len(df)} candidates, {df.facing_mb.notna().sum()} with a 3D angle; "
          f"read {o.get('read_delay_s', 0.0)} s after the in-reach frame; turning {int(df.turning.sum())}")


# ---------- synthetic set (check 2) ----------

def synthetic(cfg=None):
    cfg = cfg or load_config()
    root = cfg["paths"]["synthetic"]
    W, H = cfg["synthetic"]["width"], cfg["synthetic"]["height"]
    from halfturn import gsr
    seq, rows, k2d, sc, bx, cams_est, cams_true = [], [], [], [], [], {}, {}
    n = 0
    for clip_dir in sorted((root / "clips").glob("SYN-*")):
        clip = clip_dir.name
        labels = json.loads((clip_dir / "Labels-GameState.json").read_text())
        truth = json.loads((clip_dir / "truth.json").read_text())
        fo = {im["image_id"]: i + 1 for i, im in enumerate(labels["images"])}
        hs = gsr.frame_homographies(labels, 4)
        Hf = {fo[k]: v[0] for k, v in hs.items()}
        for f, (K, R, t, _) in cam.clip_cameras(Hf, W, H, cfg["orient"]["focal_half_window"]).items():
            cams_est[(clip, f)] = (K, R, t)
        for c in truth["camera"]:
            cams_true[(clip, c["frame"])] = (np.array(c["K"]), np.array(c["R"]), np.array(c["t"]))
        d = np.load(root / "pose2d" / f"{clip}.npz")
        for p in truth["players"]:
            m = d["track"] == p["track_id"]
            if m.sum() < 5:
                continue
            frames = d["frame"][m]
            order = np.argsort(frames)
            frames, xy, s, b = frames[order], d["kpts"][m][order].astype(float), d["score"][m][order].astype(float), d["box"][m][order].astype(float)
            full = np.arange(frames.min(), frames.max() + 1)       # put on a full frame grid
            gx = np.full((len(full), 17, 2), np.nan); gs = np.zeros((len(full), 17)); gb = np.full((len(full), 4), np.nan)
            gx[frames - full[0]], gs[frames - full[0]], gb[frames - full[0]] = xy, s, b
            gb = pd.DataFrame(gb).interpolate(limit_direction="both").to_numpy()
            k = prepare_2d(gx, gs, cfg["pose2d_smoothing"])
            if not np.isfinite(k).all():
                continue
            tf = {fr["frame"]: fr for fr in p["frames"]}
            for f in full:
                fr = tf.get(int(f), {})
                rows.append({"clip": clip, "track_id": p["track_id"], "frame": int(f), "character": p["character"],
                             "animation": p["animation"], "truth": fr.get("facing_deg", np.nan),
                             "truth_hips": fr.get("facing_hips_deg", np.nan), "truth_shoulders": fr.get("facing_shoulders_deg", np.nan),
                             "in_frame": fr.get("in_frame", 0.0), "hidden": fr.get("hidden_by_box", 1.0),
                             "box_h": fr["bbox"][3] - fr["bbox"][1] if fr.get("bbox") else np.nan,
                             "depth_m": fr.get("depth_m", np.nan), "has_2d": int(f) in set(frames.tolist()),
                             "pelvis_x": fr["pelvis_xy"][0] if fr else np.nan, "pelvis_y": fr["pelvis_xy"][1] if fr else np.nan})
            seq += [n] * len(full); n += 1
            k2d.append(k); sc.append(gs); bx.append(gb)
    rows = pd.DataFrame(rows)
    k2d, sc, bx = np.concatenate(k2d), np.concatenate(sc), np.concatenate(bx)
    mb, vp = run_lifters(cfg, seq, k2d, sc, bx, "synthetic")
    for tag, cams in (("", cams_est), ("_truecam", cams_true)):
        res = facings_for_rows(rows, k2d, mb, vp, cams, cfg)
        for m in METHODS:
            rows[f"facing_{m}{tag}"] = res[m]
    from halfturn.db import connect
    con = connect(cfg)
    con.execute("CREATE OR REPLACE TABLE synthetic_facing AS SELECT * FROM rows")
    con.close()
    np.savez_compressed(root / "lift_pose3d.npz", k2d=k2d.astype(np.float32), mb=mb, vp=vp)
    print(f"synthetic: {len(rows)} player-frames -> table synthetic_facing")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("cameras", "lift", "synthetic"):
        sub.add_parser(c)
    args = ap.parse_args(argv)
    {"cameras": gsr_cameras, "lift": gsr_lift, "synthetic": synthetic}[args.cmd]()


if __name__ == "__main__":
    main()
