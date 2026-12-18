"""The project's DuckDB file (outside git): GSR positions, reception candidates, 2D pose, review marks.

    python -m halfturn.db load [--split test]    # label files -> tables clips and positions

Tables made here:
  clips(clip, split, game_id, action_class, frames, ...)   from gsr/clips.csv (Phase 0 summaries)
  positions(clip, frame, track_id, category, role, team, jersey,
            box_x, box_y, box_w, box_h, pitch_x, pitch_y)    one row per person or ball per frame
GSR's pitch frame: metres, origin at the centre spot, x along the length, y increasing toward the
camera's (near) side. Team "left" defends the goal at x < 0.
Labels are read straight from the Hugging Face zip over HTTP (no frames are downloaded).
"""
from __future__ import annotations

import argparse
import json

import duckdb
import pandas as pd

from halfturn.utils import load_config

CATEGORY = {1: "player", 2: "goalkeeper", 3: "referee", 4: "ball"}


def connect(cfg: dict | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    cfg = cfg or load_config()
    path = cfg["paths"]["duckdb"]
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def positions_frame(labels: dict) -> pd.DataFrame:
    """One row per person or ball per frame from one Labels-GameState.json."""
    clip = labels["info"]["name"]
    frame_of = {im["image_id"]: i + 1 for i, im in enumerate(labels["images"])}
    rows = []
    for a in labels["annotations"]:
        cat = a.get("category_id")
        if cat not in CATEGORY or a["image_id"] not in frame_of:
            continue
        b, p = a.get("bbox_image") or {}, a.get("bbox_pitch") or {}
        at = a.get("attributes") or {}
        rows.append((clip, frame_of[a["image_id"]], a.get("track_id"), CATEGORY[cat], at.get("role"),
                     at.get("team"), at.get("jersey"), b.get("x"), b.get("y"), b.get("w"), b.get("h"),
                     p.get("x_bottom_middle"), p.get("y_bottom_middle")))
    cols = ["clip", "frame", "track_id", "category", "role", "team", "jersey",
            "box_x", "box_y", "box_w", "box_h", "pitch_x", "pitch_y"]
    return pd.DataFrame(rows, columns=cols)


def load(split: str = "test", cfg: dict | None = None) -> None:
    from halfturn.remote_zip import open_remote_zip
    cfg = cfg or load_config()
    con = connect(cfg)
    clips = pd.read_csv(cfg["paths"]["gsr_summaries"] / "clips.csv")
    con.execute("CREATE OR REPLACE TABLE clips AS SELECT * FROM clips")
    z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"][split])
    names = sorted(n for n in z.namelist() if n.endswith("Labels-GameState.json"))
    con.execute("""CREATE TABLE IF NOT EXISTS positions (clip VARCHAR, frame INTEGER, track_id INTEGER,
        category VARCHAR, role VARCHAR, team VARCHAR, jersey VARCHAR, box_x DOUBLE, box_y DOUBLE,
        box_w DOUBLE, box_h DOUBLE, pitch_x DOUBLE, pitch_y DOUBLE)""")
    done = {r[0] for r in con.execute("SELECT DISTINCT clip FROM positions").fetchall()}
    for i, name in enumerate(names):
        clip = name.split("/")[0]
        if clip in done:
            continue
        df = positions_frame(json.loads(z.read(name)))
        con.execute("INSERT INTO positions SELECT * FROM df")
        print(f"{i + 1}/{len(names)} {clip}: {len(df)} rows", flush=True)
    n = con.execute("SELECT count(DISTINCT clip), count(*) FROM positions").fetchone()
    print(f"positions: {n[0]} clips, {n[1]} rows")
    con.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("load")
    l.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    if args.cmd == "load":
        load(args.split)


if __name__ == "__main__":
    main()
