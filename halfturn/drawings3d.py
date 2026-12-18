"""STOP 2's drawings: 10 confirmed receptions, 3D against 2D.

    python -m halfturn.drawings3d [--n 10]

For each reception (confirmed by Hafiz in check 4, one per clip, picked at random with a fixed seed,
every method has an angle): the broadcast crop at the first touch with the smoothed 2D skeleton;
both lifters' 3D skeletons turned into the pitch frame and seen from above-behind; and a top view of
the pitch around the player with each method's facing arrow and the line to the opponent's goal.
The crops show broadcast frames, so the files go to ~/workspace/data/half-turn/phase2_drawings/
(outside git) and are never published.
"""
from __future__ import annotations

import argparse
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from halfturn import camera as cam
from halfturn.orient import load_cameras
from halfturn.smoke import COCO_BONES, H36M_BONES, H36M_LEFT
from halfturn.synth_geometry import wrap_deg
from halfturn.utils import load_config

COL = {"mb": "#1f77b4", "vp": "#9467bd", "2d": "#e4572e", "goal": "#2f9e44"}
NAME = {"mb": "MotionBERT", "vp": "VideoPose3D", "2d": "2D baseline"}


def pick(con, n, seed=2):
    df = con.execute("""SELECT s.* FROM receptions_shape s JOIN review_marks m USING (candidate_id)
                        WHERE m.answer = 'yes' AND s.facing_mb IS NOT NULL AND NOT isnan(s.facing_mb)
                          AND NOT isnan(s.facing_vp) AND NOT isnan(s.facing_2d) ORDER BY candidate_id""").df()
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))]
    return df.drop_duplicates("clip").head(n)


def to_pitch_3d(X_v, K, R, uv):
    Xw = (R.T @ cam.look_at_rotation(K, uv) @ np.asarray(X_v, float).T).T
    Xw = Xw - Xw[0]
    h = np.ptp(Xw[:, 2]) or 1.0
    return Xw / h                                    # height 1, for drawing only


def draw(n=10):
    from halfturn.db import connect
    from halfturn.remote_zip import open_remote_zip
    cfg = load_config()
    out = cfg["paths"]["data"] / "phase2_drawings"
    out.mkdir(parents=True, exist_ok=True)
    con = connect(cfg, read_only=True)
    chosen = pick(con, n)
    cams = load_cameras(con)
    con.close()
    P = np.load(cfg["paths"]["data"] / "lift" / "gsr_pose3d.npz", allow_pickle=True)
    z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"]["test"])
    paths = []
    for r in chosen.itertuples(index=False):
        m = (P["candidate_id"] == r.candidate_id) & (P["frame"] == r.frame)
        if not m.any() or (r.clip, int(r.frame)) not in cams:
            continue
        i = int(np.flatnonzero(m)[0])
        k2d, mb, vp = P["k2d"][i], P["mb"][i], P["vp"][i]
        K, R, t = cams[(r.clip, int(r.frame))]
        pelvis = (k2d[11] + k2d[12]) / 2
        fig = plt.figure(figsize=(13, 4.2), dpi=110)
        fig.suptitle(f"{r.clip} frame {r.frame}  ({r.team} team, {r.kind})   "
                     f"to goal: MotionBERT {abs(wrap_deg(r.to_goal_mb)):.0f} deg ({r.shape_mb}), "
                     f"VideoPose3D {abs(wrap_deg(r.to_goal_vp)):.0f} ({r.shape_vp}), 2D {abs(wrap_deg(r.to_goal_2d)):.0f} ({r.shape_2d})"
                     "\nGreen dashed = direction to the opponent's goal. Blue limbs = left side.", fontsize=9)
        # 1. crop with the 2D skeleton
        ax = fig.add_subplot(1, 4, 1)
        img = Image.open(io.BytesIO(z.read(f"{r.clip}/img1/{int(r.frame):06d}.jpg"))).convert("RGB")
        xs, ys = k2d[:, 0], k2d[:, 1]
        h = max(np.ptp(ys), 40)
        x0, x1 = xs.mean() - 1.1 * h, xs.mean() + 1.1 * h
        y0, y1 = ys.min() - 0.5 * h, ys.max() + 0.5 * h
        ax.imshow(np.asarray(img)[int(max(0, y0)):int(y1), int(max(0, x0)):int(x1)],
                  extent=(max(0, x0), x1, y1, max(0, y0)))
        for a, b in COCO_BONES:
            c = COL["mb"] if a % 2 and b % 2 else COL["2d"] if not (a % 2 or b % 2) else "w"
            ax.plot(k2d[[a, b], 0], k2d[[a, b], 1], color=c, lw=1.6)
        ax.set_title("broadcast frame, 2D pose\n(blue = left side)", fontsize=8)
        ax.axis("off")
        # 2-3. 3D skeletons in the pitch frame, seen from behind the camera, raised
        Cc = cam.camera_centre(R, t)
        foot = cam.pixel_to_plane(K, R, t, [pelvis], 0.0)[0]
        az = np.degrees(np.arctan2(Cc[1] - foot[1], Cc[0] - foot[0]))
        for j, (key, X) in enumerate((("mb", mb), ("vp", vp))):
            ax = fig.add_subplot(1, 4, 2 + j, projection="3d")
            Xw = to_pitch_3d(X, K, R, pelvis)
            for a, b in H36M_BONES:
                ax.plot(*Xw[[a, b]].T, color=COL["mb"] if (a in H36M_LEFT or b in H36M_LEFT) else COL["2d"], lw=2)
            ang = np.radians(getattr(r, f"facing_{key}"))
            ax.quiver(0, 0, -0.45, np.cos(ang) * 0.6, np.sin(ang) * 0.6, 0, color="k", lw=1.5)
            g = np.radians(r.goal_dir_deg)
            ax.quiver(0, 0, -0.45, np.cos(g) * 0.6, np.sin(g) * 0.6, 0, color=COL["goal"], lw=1.5, linestyle="--")
            ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-0.5, 0.7)
            ax.view_init(elev=25, azim=az)
            ax.set_box_aspect((1, 1, 1))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_title(f"3D, {NAME[key]}\nfrom the camera's side; black = facing", fontsize=8)
        # 4. top view of the pitch around the player
        ax = fig.add_subplot(1, 4, 4)
        px, py = r.pitch_x, r.pitch_y
        for key in ("mb", "vp", "2d"):
            a = np.radians(getattr(r, f"facing_{key}"))
            ax.annotate("", (px + 4 * np.cos(a), py + 4 * np.sin(a)), (px, py),
                        arrowprops=dict(arrowstyle="->", color=COL[key], lw=2))
            ax.plot([], [], color=COL[key], label=NAME[key])
        g = np.radians(r.goal_dir_deg)
        ax.plot([px, px + 6 * np.cos(g)], [py, py + 6 * np.sin(g)], "--", color=COL["goal"], label="to opponent's goal")
        ax.plot(px, py, "ko", ms=4)
        ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], color="0.6", lw=0.8)
        ax.axvline(0, color="0.8", lw=0.6)
        ax.set_xlim(px - 8, px + 8); ax.set_ylim(py - 8, py + 8); ax.set_aspect("equal")
        ax.annotate("camera side", (px, py - 7.5), ha="center", fontsize=7, color="0.4")
        ax.legend(fontsize=6, loc="upper right")
        ax.set_title("pitch, top view (metres)", fontsize=8)
        fig.tight_layout()
        p = out / f"{r.candidate_id}.png"
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    sheet = [Image.open(p) for p in paths]
    W = max(s.width for s in sheet)
    S = Image.new("RGB", (W, sum(s.height for s in sheet)), "white")
    y = 0
    for s in sheet:
        S.paste(s, (0, y)); y += s.height
    S.save(out / "drawings_sheet.jpg", quality=85)
    chosen.to_csv(out / "drawings.csv", index=False)
    print(f"{len(paths)} drawings in {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=10)
    draw(ap.parse_args(argv).n)


if __name__ == "__main__":
    main()
