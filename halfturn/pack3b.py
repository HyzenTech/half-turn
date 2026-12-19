"""Check 3b (v1.1): build the blind review pack on the validation split.

    python -m halfturn.pack3b              # the first review3b.build_first items (resumable)
    python -m halfturn.pack3b --more 100   # the next 100 in the same order, if 120 receptions are not reached

Rules are fixed in configs/base.yaml (review3b) before Hafiz marks anything. Eligible: every validation
candidate in the v1.1 database with an angle from every method. They are put in one order with the seed
and built in that order; the scorer takes the first 120 Hafiz marks as receptions with an arrow.

Per item: a close clip of the player (ringed in one colour throughout), a wide clip of the whole frame
(the player circled), both from a random 1.3-2.0 s before the in-reach frame to 1.0-1.4 s after, and a
minimap for every frame from the labels. Nothing from the tool reaches the page: no angle, shape or
turning flag, and not the in-reach or reading frame (the ring never changes and the clip start is
jittered). Everything goes to ~/workspace/data/half-turn/review3b/ (outside git; broadcast frames,
never published): pack.json and items/*.json are what the page sees; key.json stays with the scorer.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from halfturn import camera as cam

RING = (255, 210, 63)
_local = threading.local()
_POOL = ThreadPoolExecutor(8)
PAGE_ITEM_KEYS = {"id", "n_frames", "fps", "attacks", "minimap"}


def out_dir(cfg):
    return cfg["paths"]["data"] / "review3b"


def _zip(cfg):
    from halfturn.remote_zip import open_remote_zip
    if not hasattr(_local, "z"):
        _local.z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"][cfg["review3b"]["split"]])
    return _local.z


def fetch_frames(cfg, clip, frames):
    return dict(_POOL.map(lambda f: (f, _zip(cfg).read(f"{clip}/img1/{f:06d}.jpg")), sorted(set(frames))))


# ---------- selection (pure parts tested) ----------

def eligible(con, split: str) -> pd.DataFrame:
    """Candidates of the split with an angle from every method, in a fixed order before shuffling."""
    return con.execute("""SELECT s.candidate_id, s.clip, s.frame, s.team, k.track_id FROM receptions_shape s
                          JOIN candidates k USING (candidate_id) JOIN clips c ON c.clip = s.clip
                          WHERE c.split = ? AND NOT isnan(s.facing_vp) AND NOT isnan(s.facing_mb)
                          AND NOT isnan(s.facing_2d) ORDER BY s.candidate_id""", [split]).df()


def review_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return df.iloc[np.random.default_rng(seed).permutation(len(df))].reset_index(drop=True)


def clip_bounds(frame: int, position: int, r3b: dict, fps: float, n_frames: int = 750) -> tuple[int, int]:
    """The clip's first and last frame for the item at this position: a jittered start and end, seeded per position."""
    rng = np.random.default_rng([r3b["seed"], position])
    b = rng.uniform(*r3b["clip_before_s"])
    a = rng.uniform(*r3b["clip_after_s"])
    return max(1, int(frame) - round(b * fps)), min(n_frames, int(frame) + round(a * fps))


# ---------- drawing ----------

def minimap_frames(con, clip, f0, f1, track):
    """Per frame: [x, y, code] in the pitch frame; code: b ball, L/R team, r referee, g goalkeeper of L/R as gL/gR, me."""
    q = con.execute("""SELECT frame, track_id, category, team, pitch_x, pitch_y FROM positions
                       WHERE clip = ? AND frame BETWEEN ? AND ? AND pitch_x IS NOT NULL ORDER BY frame""",
                    [clip, f0, f1]).df()
    out = []
    for f in range(f0, f1 + 1):
        g = q[q.frame == f]
        pts = []
        for r in g.itertuples(index=False):
            if not np.isfinite(r.pitch_x):
                continue
            x, y = cam.to_pitch(r.pitch_x, r.pitch_y, "gsr")
            if int(r.track_id) == int(track) and r.category in ("player", "goalkeeper"):
                code = "me"
            elif r.category == "ball":
                code = "b"
            elif r.category == "referee":
                code = "r"
            else:
                t = {"left": "L", "right": "R"}.get(r.team, "?")
                code = ("g" + t) if r.category == "goalkeeper" else t
            pts.append([round(float(x), 1), round(float(y), 1), code])
        out.append(pts)
    return out


def _encoder(path, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-g", "10",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def make_item(cfg, con, r, item_id, f0, f1, imgs):
    """Write <id>.mp4 (close), <id>_wide.mp4 and items/<id>.json for one candidate."""
    out, fps = out_dir(cfg), cfg["gsr"]["fps"]
    b = con.execute("""SELECT frame, box_x, box_y, box_w, box_h FROM positions WHERE clip = ? AND track_id = ?
                       AND frame BETWEEN ? AND ? ORDER BY frame""", [r.clip, int(r.track_id), f0, f1]).df().set_index("frame")
    b = b.reindex(range(f0, f1 + 1)).interpolate(limit_direction="both")
    cx = (b.box_x + b.box_w / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    cy = (b.box_y + b.box_h / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    W = float(np.clip(7 * np.median(b.box_h), 480, 1920))
    H = W * 9 / 16
    close, wide = _encoder(out / "clips" / f"{item_id}.mp4", fps), _encoder(out / "clips" / f"{item_id}_wide.mp4", fps)
    n = f1 - f0 + 1
    for i, f in enumerate(range(f0, f1 + 1)):
        img = Image.open(io.BytesIO(imgs[f])).convert("RGB")
        bb = b.loc[f]
        x0 = float(np.clip(cx[i] - W / 2, 0, 1920 - W))
        y0 = float(np.clip(cy[i] - H / 2, 0, 1080 - H))
        crop = img.crop((int(x0), int(y0), int(x0 + W), int(y0 + H))).resize((640, 360))
        d = ImageDraw.Draw(crop)
        s = 640 / W
        fx, fy = (bb.box_x + bb.box_w / 2 - x0) * s, (bb.box_y + bb.box_h - y0) * s
        rw = max(bb.box_w * s * 0.8, 10)
        d.ellipse([fx - rw, fy - 5, fx + rw, fy + 5], outline=RING, width=2)
        d.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
        d.text((6, 3), f"frame {i + 1} of {n}", fill=(220, 220, 220))
        close.stdin.write(crop.tobytes())
        full = img.resize((640, 360))
        dd = ImageDraw.Draw(full)
        sx = 640 / 1920
        dd.ellipse([(bb.box_x - 12) * sx, (bb.box_y - 12) * sx, (bb.box_x + bb.box_w + 12) * sx,
                    (bb.box_y + bb.box_h + 12) * sx], outline=RING, width=2)
        dd.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
        dd.text((6, 3), f"frame {i + 1} of {n}", fill=(220, 220, 220))
        wide.stdin.write(full.tobytes())
    for p in (close, wide):
        p.stdin.close()
        p.wait()
    item = {"id": item_id, "n_frames": n, "fps": fps, "attacks": "right" if r.team == "left" else "left",
            "minimap": minimap_frames(con, r.clip, f0, f1, int(r.track_id))}
    (out / "items" / f"{item_id}.json").write_text(json.dumps(item, separators=(",", ":")))
    return item


def build(n_items: int | None = None, more: int = 0):
    from halfturn import v11
    from halfturn.db import connect
    cfg = v11.config()
    r3b, fps = cfg["review3b"], cfg["gsr"]["fps"]
    out = out_dir(cfg)
    for d in ("clips", "items"):
        (out / d).mkdir(parents=True, exist_ok=True)
    con = connect(cfg, read_only=True)
    order = review_order(eligible(con, r3b["split"]), r3b["seed"])
    have = len(json.loads((out / "key.json").read_text())) if (out / "key.json").exists() else 0
    n = min(len(order), n_items or max(have + more, r3b["build_first"]))
    todo = order.head(n).assign(pos=range(n))
    todo["id"] = [f"B{p + 1:03d}" for p in todo.pos]
    bounds = [clip_bounds(r.frame, r.pos, r3b, fps) for r in todo.itertuples()]
    todo["f0"], todo["f1"] = [b[0] for b in bounds], [b[1] for b in bounds]
    for clip, g in todo.groupby("clip"):
        need = g[[not ((out / "items" / f"{i}.json").exists() and (out / "clips" / f"{i}_wide.mp4").exists())
                  for i in g.id]]
        if need.empty:
            continue
        imgs = fetch_frames(cfg, clip, [f for r in need.itertuples() for f in range(r.f0, r.f1 + 1)])
        for r in need.itertuples():
            make_item(cfg, con, r, r.id, int(r.f0), int(r.f1), imgs)
        print(f"{clip}: {len(need)} items ({len(imgs)} frames read)", flush=True)
    con.close()
    key = [{"id": r.id, "candidate_id": r.candidate_id, "clip": r.clip, "frame": int(r.frame), "f0": int(r.f0),
            "f1": int(r.f1)} for r in todo.itertuples()]
    (out / "key.json").write_text(json.dumps(key, indent=1))
    (out / "pack.json").write_text(json.dumps({"items": [k["id"] for k in key], "receptions": r3b["receptions"],
                                               "eligible": len(order)}))
    print(f"pack: {len(key)} of {len(order)} eligible items in {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--more", type=int, default=0, help="build this many more items, in the same order")
    ap.add_argument("--first", type=int, default=None, help="build only the first N items (a trial)")
    a = ap.parse_args(argv)
    build(a.first, a.more)


if __name__ == "__main__":
    main()
