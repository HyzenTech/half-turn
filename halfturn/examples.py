"""STOP 1's drawings: example receptions with the raw and smoothed 2D skeleton.

    python -m halfturn.examples [--n 10]

Picks n candidates spread over clips and kinds (largest boxes first, so the pose is visible), reads
four frames of each straight from the Hugging Face test zip (1 s and 0.5 s before the touch, the
touch, 0.4 s after), and draws a crop around the receiver: raw keypoints faint, smoothed skeleton
in colour (blue = left side), the ball's box in yellow. The crops show broadcast frames, so they are
written outside git (~/workspace/data/half-turn/phase1_examples/) and never published.
"""
from __future__ import annotations

import argparse
import io
import json

import numpy as np
from PIL import Image, ImageDraw

from halfturn.utils import load_config

COCO_BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
              (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
OFFSETS = [-25, -12, 0, 10]          # frames relative to the first touch
LEFT, RIGHT, MID = (46, 134, 171), (228, 87, 46), (200, 200, 200)


def pick(con, n: int) -> list[dict]:
    q = """SELECT c.candidate_id, c.clip, c.frame, c.track_id, c.kind, c.team, c.jersey, c.role, p.box_h
           FROM candidates c JOIN positions p ON p.clip = c.clip AND p.frame = c.frame AND p.track_id = c.track_id
           WHERE c.candidate_id IN (SELECT DISTINCT candidate_id FROM pose2d)
           ORDER BY p.box_h DESC"""
    rows = con.execute(q).df().to_dict("records")
    chosen, clips = [], set()
    for kind_first in (True, False):
        for r in rows:
            if len(chosen) >= n:
                break
            if r["clip"] in clips or r in chosen:
                continue
            if kind_first and r["kind"] != "pass_or_loose":
                continue
            chosen.append(r)
            clips.add(r["clip"])
    return chosen[:n]


def draw(n: int = 10) -> list[str]:
    from halfturn.db import connect
    from halfturn.remote_zip import open_remote_zip
    cfg = load_config()
    out = cfg["paths"]["data"] / "phase1_examples"
    out.mkdir(parents=True, exist_ok=True)
    con = connect(cfg, read_only=True)
    chosen = pick(con, n)
    z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"]["test"])
    files, strips = [], []
    for r in chosen:
        pose = con.execute("SELECT frame, joint, x, y, score, x_s, y_s FROM pose2d WHERE candidate_id = ? ORDER BY frame, joint",
                           [r["candidate_id"]]).df()
        boxes = con.execute("""SELECT frame, track_id, category, box_x, box_y, box_w, box_h FROM positions
                               WHERE clip = ? AND frame BETWEEN ? AND ?""",
                            [r["clip"], r["frame"] + min(OFFSETS), r["frame"] + max(OFFSETS)]).df()
        tiles = []
        for off in OFFSETS:
            f = r["frame"] + off
            me = boxes[(boxes.frame == f) & (boxes.track_id == r["track_id"])]
            p = pose[pose.frame == f]
            if me.empty or p.empty:
                continue
            img = Image.open(io.BytesIO(z.read(f"{r['clip']}/img1/{f:06d}.jpg"))).convert("RGB")
            b = me.iloc[0]
            pad = 0.6 * max(b.box_w, b.box_h)
            x0, y0 = max(0, b.box_x - pad), max(0, b.box_y - pad)
            x1, y1 = min(1920, b.box_x + b.box_w + pad), min(1080, b.box_y + b.box_h + pad)
            crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
            s = 360 / crop.height
            crop = crop.resize((int(crop.width * s), 360))
            d = ImageDraw.Draw(crop)
            P = lambda x, y: ((x - int(x0)) * s, (y - int(y0)) * s)
            for bb in boxes[(boxes.frame == f) & (boxes.category == "ball")].itertuples():
                d.rectangle([*P(bb.box_x, bb.box_y), *P(bb.box_x + bb.box_w, bb.box_y + bb.box_h)], outline=(255, 210, 63), width=2)
            raw = p[["x", "y"]].to_numpy()
            sm = p[["x_s", "y_s"]].to_numpy()
            for (xr, yr) in raw:
                if np.isfinite(xr):
                    cx, cy = P(xr, yr)
                    d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], outline=(255, 255, 255))
            for i, j in COCO_BONES:
                if np.isfinite(sm[[i, j]]).all():
                    c = LEFT if i % 2 and j % 2 else RIGHT if not (i % 2 or j % 2) else MID
                    d.line([P(*sm[i]), P(*sm[j])], fill=c, width=3)
            d.rectangle([0, 0, crop.width, 18], fill=(0, 0, 0))
            d.text((4, 3), f"{off / 25:+.1f} s" if off else "touch", fill=(255, 255, 255))
            tiles.append(crop)
        if not tiles:
            continue
        W = sum(t.width for t in tiles) + 6 * (len(tiles) - 1)
        strip = Image.new("RGB", (W, 384), (15, 23, 32))
        x = 0
        for t in tiles:
            strip.paste(t, (x, 24)); x += t.width + 6
        who = f"{'GK ' if r['role'] == 'goalkeeper' else ''}{'#' + r['jersey'] if r['jersey'] else 'track ' + str(r['track_id'])} ({r['team']})"
        ImageDraw.Draw(strip).text((4, 5), f"{r['clip']} frame {r['frame']}  {who}  {r['kind']}", fill=(230, 237, 243))
        path = out / f"{r['candidate_id']}.jpg"
        strip.save(path, quality=88)
        files.append(str(path))
        strips.append(strip)
    con.close()
    if strips:
        W = max(s.width for s in strips)
        sheet = Image.new("RGB", (W, sum(s.height for s in strips)), (15, 23, 32))
        y = 0
        for s in strips:
            sheet.paste(s, (0, y)); y += s.height
        sheet.save(out / "examples_sheet.jpg", quality=85)
    (out / "examples.json").write_text(json.dumps(chosen, default=str, indent=1))
    print(f"{len(files)} examples in {out}")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args(argv)
    draw(args.n)


if __name__ == "__main__":
    main()
