"""Check 6, classifier step C3: build the features from the frozen labels, then train and choose settings.

    python -m halfturn.train_actions features   # frozen labels + pose -> <data>/lift/actions_features.npz
    python -m halfturn.train_actions select     # train on train, choose on validation (pose env), results/actions_c3.md

Feature sets (configs/base.yaml check6.features), the same 41 window frames (1.0 s before the moment to 0.6 s
after) for every set:
- 2d: smoothed RTMPose keypoints minus the pelvis (mid-hips), divided by the player's box height, plus the
  keypoint score (51 channels);
- 3d: VideoPose3D root-relative 17 joints (51), the main 3D run; mb: MotionBERT-Lite the same way;
- 2d_speed and 3d_speed: the same plus the player's pitch speed from the labels (described only).
Windows Hafiz labelled "other" are left out. Gaps (a frame without a smoothed point or a lift) are filled
along time per joint, nearest value at the ends. Only train and validation rows are used here; the test rows
are written to the file but the model code does not read them before step C4.
"""
from __future__ import annotations

import argparse
import json
import subprocess

import duckdb
import numpy as np

from halfturn.actions import config
from halfturn.label_actions import load_frozen
from halfturn.pack_actions import out_dir

CLASSES = ["pass", "shot", "challenge", "run"]
LHIP, RHIP = 11, 12                     # COCO order (RTMPose)


def fill_time(a: np.ndarray) -> np.ndarray:
    """Fill NaNs along axis 0 per column by linear interpolation, nearest value at the ends; all-NaN -> 0."""
    a = a.reshape(a.shape[0], -1).astype(np.float64).copy()
    t = np.arange(len(a))
    for j in range(a.shape[1]):
        ok = np.isfinite(a[:, j])
        if not ok.any():
            a[:, j] = 0.0
        elif not ok.all():
            a[:, j] = np.interp(t, t[ok], a[ok, j])
    return a


def features_2d(xy: np.ndarray, score: np.ndarray, box_h: np.ndarray) -> np.ndarray:
    """xy (T,17,2) smoothed pixels (NaN = empty), score (T,17), box_h (T,) -> (T,51)."""
    pelvis = (xy[:, LHIP] + xy[:, RHIP]) / 2
    rel = (xy - pelvis[:, None, :]) / box_h[:, None, None]
    rel = fill_time(rel).reshape(len(xy), 17, 2)
    sc = np.where(np.isfinite(xy[..., 0]), np.nan_to_num(score), 0.0)
    return np.concatenate([rel, sc[..., None]], axis=2).reshape(len(xy), 51)


def speed(px: np.ndarray, py: np.ndarray, fps: float) -> np.ndarray:
    x, y = fill_time(np.stack([px, py], 1)).T
    v = np.hypot(np.gradient(x), np.gradient(y)) * fps
    return np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def build_features(cfg=None) -> dict:
    cfg = cfg or config()
    labels = load_frozen(cfg)
    key = {k["id"]: k for k in json.loads((out_dir(cfg) / "key.json").read_text())}
    fps = cfg["gsr"]["fps"]
    with np.load(cfg["paths"]["data"] / "lift" / "actions_pose3d.npz", allow_pickle=True) as z:
        lift = {k: z[k] for k in ("candidate_id", "frame", "vp", "mb")}      # read each array once
    idx = {}
    for i, (c, f) in enumerate(zip(lift["candidate_id"], lift["frame"])):
        idx[(str(c), int(f))] = i
    con = duckdb.connect(str(cfg["actions"]["duckdb"]), read_only=True)
    pose = con.sql("select candidate_id, frame, joint, x_s, y_s, score from pose2d").df()
    pos = con.sql("select clip, track_id, frame, box_h, pitch_x, pitch_y from positions").df()
    con.close()
    pose = {c: g for c, g in pose.groupby("candidate_id")}
    pos = {k: g.set_index("frame") for k, g in pos.groupby(["clip", "track_id"])}
    out = {k: [] for k in ("2d", "3d", "mb", "2d_speed", "3d_speed")}
    meta = {"id": [], "y": [], "split": [], "clip": [], "game_id": [], "filled_3d": []}
    for iid in sorted(labels):
        lab = labels[iid]
        if lab not in CLASSES:
            continue
        k = key[iid]
        frames = np.arange(k["w0"], k["w1"] + 1)
        g = pose[k["candidate_id"]]
        xy = np.full((len(frames), 17, 2), np.nan)
        sc = np.zeros((len(frames), 17))
        rows = g[(g.frame >= k["w0"]) & (g.frame <= k["w1"])]
        fi, ji = rows.frame.to_numpy() - k["w0"], rows.joint.to_numpy()
        xy[fi, ji, 0], xy[fi, ji, 1], sc[fi, ji] = rows.x_s, rows.y_s, rows.score
        p = pos[(k["clip"], k["track_id"])].reindex(np.arange(k["f0"], k["f1"] + 1))
        bh = fill_time(p.box_h.loc[frames].to_numpy()[:, None])[:, 0]
        sp = speed(p.pitch_x.to_numpy(), p.pitch_y.to_numpy(), fps)[frames - k["f0"]]
        f2 = features_2d(xy, sc, bh)
        li = [idx.get((k["candidate_id"], int(f))) for f in frames]
        vp = np.stack([lift["vp"][i] if i is not None else np.full((17, 3), np.nan) for i in li])
        mb = np.stack([lift["mb"][i] if i is not None else np.full((17, 3), np.nan) for i in li])
        f3, fm = fill_time(vp), fill_time(mb)
        out["2d"].append(f2)
        out["3d"].append(f3)
        out["mb"].append(fm)
        out["2d_speed"].append(np.concatenate([f2, sp[:, None]], 1))
        out["3d_speed"].append(np.concatenate([f3, sp[:, None]], 1))
        meta["id"].append(iid)
        meta["y"].append(CLASSES.index(lab))
        meta["split"].append(k["split"])
        meta["clip"].append(k["clip"])
        meta["game_id"].append(k["game_id"])
        meta["filled_3d"].append(int(sum(i is None for i in li)))
    arr = {f"X_{k}": np.stack(v).astype(np.float32) for k, v in out.items()}
    arr.update({k: np.array(v) for k, v in meta.items()})
    return arr


def features_main():
    cfg = config()
    arr = build_features(cfg)
    path = cfg["paths"]["data"] / "lift" / "actions_features.npz"
    np.savez_compressed(path, **arr)
    for k in [k for k in arr if k.startswith("X_")]:
        assert np.isfinite(arr[k]).all(), k
    sp, y = arr["split"], arr["y"]
    print(f"wrote {path}: " + ", ".join(f"{k} {arr[k].shape}" for k in arr if k.startswith("X_")))
    for s in ("train", "validation", "test"):
        print(f"  {s}: {int((sp == s).sum())} windows, " +
              ", ".join(f"{c} {int(((sp == s) & (y == i)).sum())}" for i, c in enumerate(CLASSES)))
    print(f"  3D frames filled in the window: {int(arr['filled_3d'].sum())} of {arr['filled_3d'].size * 41}")


def select_main():
    cfg = config()
    c6 = cfg["check6"]
    work = cfg["paths"]["data"] / "actions_models"
    work.mkdir(parents=True, exist_ok=True)
    grid = work / "grid.json"
    grid.write_text(json.dumps({"grid": c6["grid"], "seeds": c6["seeds"], "models": c6["models"]}))
    m = cfg["paths"]["models"]
    cmd = [str(m / "poseenv/bin/python"), "-W", "ignore", "-m", "halfturn.actions_model", "select",
           "--features", str(cfg["paths"]["data"] / "lift" / "actions_features.npz"), "--out", str(work),
           "--grid", str(grid)]
    subprocess.run(cmd, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["features", "select"])
    a = ap.parse_args(argv)
    features_main() if a.cmd == "features" else select_main()


if __name__ == "__main__":
    main()
