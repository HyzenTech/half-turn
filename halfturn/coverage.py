"""Phase 0 coverage table for SoccerNet GSR, from label files only (no frames downloaded).

    python -m halfturn.coverage                  # train, validation, test
    python -m halfturn.coverage --splits test

Writes one row per clip to <gsr_summaries>/clips.csv (outside git) and the table to
results/coverage.md. Each label file is read from the remote zip, summarised and dropped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import pandas as pd

from halfturn import gsr
from halfturn.remote_zip import open_remote_zip
from halfturn.utils import REPO_ROOT, load_config


def summarise_split(cfg: dict, split: str) -> tuple[list[dict], dict]:
    g = cfg["gsr"]
    z = open_remote_zip(g["repo"], g["zips"][split])
    names = z.namelist()
    info_name = next((n for n in names if n.endswith("sequences_info.json")), None)
    seq_info = json.loads(z.read(info_name)) if info_name else {}
    label_files = sorted(n for n in names if n.endswith("Labels-GameState.json"))
    rows = []
    for i, name in enumerate(label_files, 1):
        labels = gsr.load_labels(z.read(name))
        s = gsr.clip_summary(labels, g["homography_ok_m"], g["min_ground_points"])
        s["split"] = split
        rows.append(s)
        print(f"  {split} {i}/{len(label_files)} {s['clip']}", file=sys.stderr, flush=True)
    extra = {"zip_entries": len(names), "label_files": len(label_files),
             "frames_in_zip": sum(n.endswith(".jpg") for n in names),
             "sequences_info_clips": {k: len(v) for k, v in seq_info.items() if isinstance(v, list)},
             "version": seq_info.get("version")}
    return rows, extra


def to_markdown(rows: list[dict], extras: dict, cfg: dict) -> str:
    df = pd.DataFrame(rows)
    fmt = {c: "{:.1f}" for c in df.columns if c.endswith("%")}
    fmt.update({"box_h_p50_median_px": "{:.0f}", "box_h_p10_min_px": "{:.0f}"})
    for c, f in fmt.items():
        df[c] = df[c].map(f.format)
    df = df.rename(columns={
        "camera_flag_%": "camera flag %", "homography_ok_%": "calibration usable %",
        "ball_box_%": "ball box %", "player_boxes": "player boxes",
        "box_h_p50_median_px": "box height p50 (px)", "box_h_p10_min_px": "lowest clip p10 (px)",
        "box_h_under_80_%": "boxes under 80 px %"})
    g = cfg["gsr"]
    lines = [
        "# Coverage: SoccerNet GSR (SN-GSR-2025, labels v1.3)",
        "",
        f"Built {dt.date.today().isoformat()} by `python -m halfturn.coverage` from the label files only;",
        "no frames were downloaded. Frames are 1920x1080 at 25 fps, 750 per clip.",
        "",
        df.to_markdown(index=False),
        "",
        "- **camera flag %**: frames the labels mark `has_labeled_camera`.",
        f"- **calibration usable %**: frames where a homography fitted to at least {g['min_ground_points']} "
        "people's ground points (box bottom-middle to `bbox_pitch_raw`) has a median error under "
        f"{g['homography_ok_m']} m. GSR v1.3 ships no camera matrices, so this fit is the calibration.",
        "- **ball box %**: frames with a ball box (the ball is often out of shot or hidden).",
        "- **box height**: player and goalkeeper boxes, px at 1080p. The p50 column is the median of the "
        "clips' medians; the p10 column is the smallest clip p10.",
        "",
        "Zip contents: " + "; ".join(f"{k}: {v['label_files']} label files, {v['frames_in_zip']} frames"
                                     for k, v in extras.items()) + ".",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args(argv)
    cfg = load_config()
    out_dir = cfg["paths"]["gsr_summaries"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, extras = [], {}
    for split in args.splits:
        r, extras[split] = summarise_split(cfg, split)
        rows += r
    pd.DataFrame(rows).to_csv(out_dir / "clips.csv", index=False)
    (out_dir / "zip_contents.json").write_text(json.dumps(extras, indent=1))
    table = gsr.coverage_rows(rows)
    md = to_markdown(table, extras, cfg)
    (REPO_ROOT / "results" / "coverage.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
