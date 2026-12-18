"""Phase 3: build the blind review pack for checks 1 and 3.

    python -m halfturn.pack3

Rules are fixed in configs/base.yaml (review3) before Hafiz marks anything.

Check 1 (is the 2D pose usable?): 100 player crops, 50 close (box at least close_box_px tall) and 50
wide, one frame each from different candidates' windows, picked at random with the seed, shuffled.
Each crop shows the 2D skeleton exactly as the tool uses it (smoothed, gaps filled).

Check 3 (would a coach agree?): every reception Hafiz confirmed in check 4 that has an angle from
every method, plus check3_extra candidates from the clips he did not review (he first says whether
each is a reception). Per item: a 2-second clip around the player (1.5 s before the first touch to
0.5 s after, the player ringed, the touch marked), the full frame at the touch, and a minimap from the
labels. No model output goes into the pack: the page cannot show it.

Everything goes to ~/workspace/data/half-turn/review3/ (outside git; broadcast frames, never
published). pack.json is what the page sees; key.json (which item is which candidate) stays with the
server and the scorer.
"""
from __future__ import annotations

import io
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from halfturn import camera as cam
from halfturn.smoke import COCO_BONES
from halfturn.utils import load_config

LEFT, RIGHT = (46, 134, 171), (228, 87, 46)
_local = threading.local()


def _zip(cfg):
    from halfturn.remote_zip import open_remote_zip
    if not hasattr(_local, "z"):
        _local.z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"]["test"])
    return _local.z


_POOL = ThreadPoolExecutor(8)          # one pool for the run: each thread opens the remote zip once


def fetch_frames(cfg, clip, frames):
    names = {f: f"{clip}/img1/{f:06d}.jpg" for f in frames}
    return dict(_POOL.map(lambda f: (f, _zip(cfg).read(names[f])), sorted(names)))


def select(con, cfg):
    r3 = cfg["review3"]
    rng = np.random.default_rng(r3["seed"])
    P = np.load(cfg["paths"]["data"] / "lift" / "gsr_pose3d.npz", allow_pickle=True)
    rows = pd.DataFrame({"candidate_id": P["candidate_id"], "frame": P["frame"], "i": np.arange(len(P["frame"]))})
    boxes = con.execute("""SELECT k.candidate_id, q.frame, q.box_h FROM candidates k JOIN positions q
                           ON q.clip = k.clip AND q.track_id = k.track_id""").df()
    rows = rows.merge(boxes, on=["candidate_id", "frame"], how="inner")
    rows["close"] = rows.box_h >= r3["close_box_px"]
    c1, used = [], set()
    for close in (True, False):
        g = rows[(rows.close == close) & ~rows.candidate_id.isin(used)]
        g = g.iloc[rng.permutation(len(g))].drop_duplicates("candidate_id").head(r3["check1_crops"] // 2)
        c1.append(g)
        used |= set(g.candidate_id)
    c1 = pd.concat(c1).iloc[rng.permutation(r3["check1_crops"])].reset_index(drop=True)
    shp = con.execute("""SELECT s.*, m.answer FROM receptions_shape s LEFT JOIN review_marks m USING (candidate_id)
                         WHERE NOT isnan(s.facing_vp) AND NOT isnan(s.facing_mb) AND NOT isnan(s.facing_2d)
                         ORDER BY s.candidate_id""").df()
    reviewed = set(con.execute("SELECT DISTINCT clip FROM review_marks").df()["clip"])
    conf = shp[shp.answer == "yes"].assign(confirmed=True)
    pool = shp[~shp["clip"].isin(reviewed)]
    extra = pool.iloc[rng.permutation(len(pool))].head(r3["check3_extra"]).assign(confirmed=False)
    c3 = pd.concat([conf, extra])
    c3 = c3.iloc[rng.permutation(len(c3))].reset_index(drop=True)
    return c1, c3, P


def draw_check1(cfg, c1, P, con, out):
    meta = con.execute("SELECT candidate_id, clip, track_id FROM candidates").df().set_index("candidate_id")
    key = []
    for clip, g in c1.assign(clip=c1.candidate_id.map(meta["clip"])).groupby("clip"):
        imgs = fetch_frames(cfg, clip, g.frame.astype(int).tolist())
        for r in g.itertuples():
            k = P["k2d"][r.i]
            img = Image.open(io.BytesIO(imgs[int(r.frame)])).convert("RGB")
            h = max(np.ptp(k[:, 1]), 40)
            cx, cy = k[:, 0].mean(), k[:, 1].mean()
            box = (int(max(0, cx - 1.0 * h)), int(max(0, cy - 0.9 * h)), int(min(1920, cx + 1.0 * h)), int(min(1080, cy + 0.9 * h)))
            crop = img.crop(box)
            s = 420 / crop.height
            crop = crop.resize((int(crop.width * s), 420))
            d = ImageDraw.Draw(crop)
            p = lambda x, y: ((x - box[0]) * s, (y - box[1]) * s)
            for a, b in COCO_BONES:
                c = LEFT if a % 2 and b % 2 else RIGHT if not (a % 2 or b % 2) else (240, 240, 240)
                d.line([p(*k[a]), p(*k[b])], fill=c, width=3)
            for x, y in k:
                cx_, cy_ = p(x, y)
                d.ellipse([cx_ - 3, cy_ - 3, cx_ + 3, cy_ + 3], fill=(255, 255, 255))
            cid = f"C{r.Index + 1:03d}"
            crop.save(out / "check1" / f"{cid}.jpg", quality=90)
            key.append({"id": cid, "candidate_id": r.candidate_id, "frame": int(r.frame), "box_h": float(r.box_h),
                        "close": bool(r.close)})
        print("check1", clip, len(g), flush=True)
    return sorted(key, key=lambda x: x["id"])


def minimap(con, clip, frame, track):
    q = con.execute("""SELECT track_id, category, role, team, pitch_x, pitch_y FROM positions
                       WHERE clip = ? AND frame = ?""", [clip, frame]).df()
    pts = []
    for r in q.itertuples(index=False):
        if r.pitch_x is None or not np.isfinite(r.pitch_x):
            continue
        x, y = cam.to_pitch(r.pitch_x, r.pitch_y, "gsr")
        pts.append({"x": round(float(x), 2), "y": round(float(y), 2), "cat": r.category,
                    "team": r.team if isinstance(r.team, str) else None, "me": int(r.track_id) == int(track)})
    return pts


def make_clip(cfg, con, r, out, item_id):
    r3, fps = cfg["review3"], cfg["gsr"]["fps"]
    f0 = max(1, r.frame - round(r3["clip_before_s"] * fps))
    f1 = min(750, r.frame + round(r3["clip_after_s"] * fps))
    track = con.execute("SELECT track_id FROM candidates WHERE candidate_id = ?", [r.candidate_id]).fetchone()[0]
    b = con.execute("""SELECT frame, box_x, box_y, box_w, box_h FROM positions WHERE clip = ? AND track_id = ?
                       AND frame BETWEEN ? AND ? ORDER BY frame""", [r.clip, track, f0, f1]).df().set_index("frame")
    b = b.reindex(range(f0, f1 + 1)).interpolate(limit_direction="both")
    cx = (b.box_x + b.box_w / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    cy = (b.box_y + b.box_h / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    W = float(np.clip(7 * np.median(b.box_h), 480, 1920))
    H = W * 9 / 16
    imgs = fetch_frames(cfg, r.clip, list(range(f0, f1 + 1)))
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "check3" / f"{item_id}.mp4")],
                            stdin=subprocess.PIPE)
    for i, f in enumerate(range(f0, f1 + 1)):
        img = Image.open(io.BytesIO(imgs[f])).convert("RGB")
        x0 = float(np.clip(cx[i] - W / 2, 0, 1920 - W))
        y0 = float(np.clip(cy[i] - H / 2, 0, 1080 - H))
        crop = img.crop((int(x0), int(y0), int(x0 + W), int(y0 + H))).resize((640, 360))
        d = ImageDraw.Draw(crop)
        s = 640 / W
        bb = b.loc[f]
        fx, fy = (bb.box_x + bb.box_w / 2 - x0) * s, (bb.box_y + bb.box_h - y0) * s
        touch = r.frame - 2 <= f <= r.frame
        rw = max(bb.box_w * s * 0.8, 10)
        d.ellipse([fx - rw, fy - 5, fx + rw, fy + 5], outline=(255, 255, 255) if touch else (255, 210, 63), width=3 if touch else 2)
        d.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
        t = (f - r.frame) / fps
        d.text((6, 3), "FIRST TOUCH" if touch else f"{t:+.1f} s", fill=(255, 255, 255) if touch else (200, 200, 200))
        proc.stdin.write(crop.tobytes())
        if f == r.frame:
            full = img.resize((640, 360))
            dd = ImageDraw.Draw(full)
            sx = 640 / 1920
            dd.ellipse([(bb.box_x - 10) * sx, (bb.box_y - 10) * sx, (bb.box_x + bb.box_w + 10) * sx,
                        (bb.box_y + bb.box_h + 10) * sx], outline=(255, 255, 255), width=2)
            full.save(out / "check3" / f"{item_id}_frame.jpg", quality=88)
    proc.stdin.close()
    proc.wait()
    return {"id": item_id, "confirmed": bool(r.confirmed), "touch_s": round((r.frame - f0) / fps, 2),
            "minimap": minimap(con, r.clip, int(r.frame), track),
            "attacks": "right" if r.team == "left" else "left"}


def build():
    from halfturn.db import connect
    cfg = load_config()
    out = cfg["paths"]["data"] / "review3"
    (out / "check1").mkdir(parents=True, exist_ok=True)
    (out / "check3").mkdir(parents=True, exist_ok=True)
    con = connect(cfg, read_only=True)
    c1, c3, P = select(con, cfg)
    key1 = draw_check1(cfg, c1, P, con, out)
    items, key3 = [], []
    for i, r in enumerate(c3.itertuples(index=False)):
        item_id = f"R{i + 1:03d}"
        if not (out / "check3" / f"{item_id}.mp4").exists() or not (out / "pack_items" / f"{item_id}.json").exists():
            it = make_clip(cfg, con, r, out, item_id)
            (out / "pack_items").mkdir(exist_ok=True)
            (out / "pack_items" / f"{item_id}.json").write_text(json.dumps(it))
        items.append(json.loads((out / "pack_items" / f"{item_id}.json").read_text()))
        key3.append({"id": item_id, "candidate_id": r.candidate_id, "clip": r.clip, "frame": int(r.frame),
                     "confirmed": bool(r.confirmed)})
        print("check3", item_id, r.clip, r.frame, flush=True)
    con.close()
    (out / "pack.json").write_text(json.dumps({"check1": [{"id": k["id"]} for k in key1], "check3": items}))
    (out / "key.json").write_text(json.dumps({"check1": key1, "check3": key3}, indent=1))
    print(f"pack: {len(key1)} crops, {len(items)} reception clips in {out}")


if __name__ == "__main__":
    build()
