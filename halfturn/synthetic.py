"""Check 2's synthetic set: make the clip specs, run Blender on each, and check what came out.

    python -m halfturn.synthetic build [--clips N] [--only SYN-000]   # renders, resumable
    python -m halfturn.synthetic check                               # results/synthetic_set.md

Everything random is drawn here from the config's seed and written to each clip's spec.json, so
blender/build_synthetic.py rebuilds a clip exactly. The Windows Blender (configs/base.yaml: blender.exe)
is run from WSL in background mode. Outputs go to ~/workspace/data/half-turn/synthetic/clips/ (outside
git). Mixamo content: evaluation only, never training; never commit or share the files or renders.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from halfturn.synth_geometry import angle_diff_deg, facing_deg, pixel_to_ground
from halfturn.utils import REPO_ROOT, load_config

BLENDER_SCRIPT = REPO_ROOT / "blender" / "build_synthetic.py"
PLAYER_HEIGHT_M = 1.8


def winpath(p: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()


def clip_name(i: int) -> str:
    return f"SYN-{i:03d}"


def make_spec(i: int, cfg: dict, anim_order: list[str]) -> dict:
    """The fixed random choices for clip i (players, moves, camera, sun)."""
    s = cfg["synthetic"]
    rng = np.random.default_rng([s["seed"], i])
    u = lambda lo_hi: float(rng.uniform(*lo_hi))
    centre = np.array([u(s["play_area"]["x_m"]), u(s["play_area"]["y_m"])])
    min_sep, max_r = s["spacing_m"]
    positions = []
    while len(positions) < s["players_per_clip"]:
        r, a = math.sqrt(rng.uniform(0, 1)) * max_r, rng.uniform(0, 2 * math.pi)
        p = centre + r * np.array([math.cos(a), math.sin(a)])
        if all(np.linalg.norm(p - q) >= min_sep for q in positions):
            positions.append(p)
    chars = list(rng.permutation(s["characters"])[: s["players_per_clip"]])
    players = []
    for k, (pos, ch) in enumerate(zip(positions, chars)):
        name = anim_order[(i * s["players_per_clip"] + k) % len(anim_order)]
        a = s["animations"][name]
        clip_action_frames = s["frames"] * 30.0 / s["fps"]
        if a["cyclic"]:
            offset = float(rng.uniform(0, a["frames"]))
        elif a["frames"] > clip_action_frames:
            offset = float(rng.uniform(0, a["frames"] - clip_action_frames))
        else:
            offset = float(rng.uniform(-15, 0))       # hold the first pose briefly, then play once
        players.append({"character": str(ch), "animation": name, "x": float(pos[0]), "y": float(pos[1]),
                        "rotation_deg": float(rng.uniform(0, 360)), "offset_frames": round(offset, 2),
                        "action_frames": a["frames"], "cyclic": a["cyclic"], "move": a.get("move"),
                        "speed_mps": a.get("speed_mps", 0.0)})
    c = s["camera"]
    cam = np.array([u(c["x_m"]), -34.0 - u(c["back_from_touchline_m"]), u(c["height_m"])])
    dist = float(np.linalg.norm(np.append(centre, 1.0) - cam))
    box_h = u(s["box_height_px"])
    lens = box_h * dist / PLAYER_HEIGHT_M * c["sensor_width_mm"] / s["width"]
    return {"name": clip_name(i), "seed": int(rng.integers(2**31)), "fps": s["fps"], "frames": s["frames"],
            "width": s["width"], "height": s["height"], "jpeg_quality": s["jpeg_quality"], "render_samples": 16,
            "players": players, "group_centre": centre.tolist(), "target_box_height_px": round(box_h, 1),
            "camera": {"position": cam.round(3).tolist(), "lens_mm": round(lens, 3),
                       "sensor_width_mm": c["sensor_width_mm"], "follow_lag": c["follow_lag"],
                       "shake_deg": c["shake_deg"]},
            "sun": {"elevation_deg": u([30, 65]), "azimuth_deg": u([0, 360]), "strength": u([3.0, 4.5])}}


def make_specs(cfg: dict, n: int | None = None) -> list[dict]:
    s = cfg["synthetic"]
    names = list(s["animations"])
    order = [str(x) for x in np.random.default_rng([s["seed"], 999]).permutation(names)]
    return [make_spec(i, cfg, order) for i in range(n if n is not None else s["clips"])]


def build(cfg: dict, n: int | None = None, only: str | None = None) -> None:
    root = cfg["paths"]["synthetic"] / "clips"
    root.mkdir(parents=True, exist_ok=True)
    exe = cfg["blender"]["exe"]
    repo_w, mixamo_w = winpath(REPO_ROOT), winpath(cfg["paths"]["synthetic"] / "mixamo")
    script_w = winpath(BLENDER_SCRIPT)
    for spec in make_specs(cfg, n):
        if only and spec["name"] != only:
            continue
        out = root / spec["name"]
        if (out / "truth.json").exists() and (out / "Labels-GameState.json").exists():
            print(spec["name"], "already built")
            continue
        out.mkdir(parents=True, exist_ok=True)
        spec.update(repo=repo_w, mixamo_dir=mixamo_w, out_dir=winpath(out))
        (out / "spec.json").write_text(json.dumps(spec, indent=1))
        t = time.time()
        r = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", script_w, "--",
                            "--spec", winpath(out / "spec.json")], capture_output=True, text=True)
        (out / "blender.log").write_text(r.stdout + r.stderr)
        tail = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("SYN") or "Error" in l][-4:]
        print(spec["name"], f"exit {r.returncode} in {time.time() - t:.0f} s", *tail, sep="\n  ", flush=True)
        if r.returncode:
            raise SystemExit(f"Blender failed on {spec['name']}: see {out / 'blender.log'}")


def check(cfg: dict) -> dict:
    """Consistency checks and coverage of the built clips; writes results/synthetic_set.md."""
    root = cfg["paths"]["synthetic"] / "clips"
    clips = sorted(p for p in root.glob("SYN-*") if (p / "truth.json").exists())
    rows, worst = [], {"facing_recomputed": 0.0, "pelvis_in_box": 1.0, "ground_point_m": 0.0}
    for c in clips:
        truth = json.loads((c / "truth.json").read_text())
        frames_on_disk = len(list((c / "img1").glob("*.jpg")))
        for pl in truth["players"]:
            for fr in pl["frames"]:
                cam = truth["camera"][fr["frame"] - 1]
                K, R, t = (np.array(cam[k]) for k in ("K", "R", "t"))
                j3 = np.array(fr["joints3d"])
                worst["facing_recomputed"] = max(worst["facing_recomputed"],
                                                 float(angle_diff_deg(facing_deg(j3)[0], fr["facing_deg"])))
                x0, y0, x1, y1 = fr["bbox_full"]
                px, py = fr["joints2d"][0]
                inside = x0 <= px <= x1 and y0 <= py <= y1
                if fr["in_frame"] > 0.99:
                    gx, gy = pixel_to_ground(K, R, t, [(x0 + x1) / 2, y1])
                    feet = (j3[3, :2] + j3[6, :2]) / 2
                    worst["ground_point_m"] = max(worst["ground_point_m"], float(np.hypot(gx - feet[0], gy - feet[1])))
                rows.append({"clip": c.name, "track": pl["track_id"], "character": pl["character"],
                             "head_top_m": float(j3[10, 2]),
                             "animation": pl["animation"], "frame": fr["frame"], "facing": fr["facing_deg"],
                             "twist": float(angle_diff_deg(fr["facing_hips_deg"], fr["facing_shoulders_deg"])),
                             "box_h": y1 - y0, "in_frame": fr["in_frame"], "hidden": fr.get("hidden_by_box", 0.0),
                             "pelvis_in_box": inside, "frames_on_disk": frames_on_disk})
    if not rows:
        raise SystemExit("no built clips")
    import pandas as pd
    df = pd.DataFrame(rows)
    worst["pelvis_in_box"] = float(df["pelvis_in_box"].mean())
    usable = df[(df.in_frame > 0.99) & (df.hidden < 0.3)]
    heights = df.groupby("character").head_top_m.median().round(2)
    worst["character_heights_m"] = heights.to_dict()
    if not heights.between(1.4, 2.0).all():
        raise SystemExit(f"a character is not human-sized: {heights.to_dict()}")
    bins = np.histogram(np.mod(usable.facing, 360), bins=12, range=(0, 360))[0]
    per_anim = usable.groupby("animation").agg(player_frames=("frame", "size"),
                                               facings_covered_deg=("facing", lambda a: int(30 * len(set((np.mod(a, 360) // 30).astype(int))))),
                                               median_twist_deg=("twist", "median")).reset_index()
    summary = {"clips": len(clips), "frames": int(df.groupby("clip").frames_on_disk.first().sum()),
               "player_tracks": int(df.groupby(["clip", "track"]).ngroups), "player_frames": len(df),
               "usable_player_frames": len(usable), "box_h_px_median": float(df.box_h.median()),
               "box_h_px_p10_p90": [float(df.box_h.quantile(0.1)), float(df.box_h.quantile(0.9))],
               "facing_per_30deg_bin": bins.tolist(), "worst": worst}
    lines = ["# Synthetic set (check 2): what was built", "",
             "Generated by `python -m halfturn.synthetic check`. Rendered Mixamo characters in Blender "
             f"{cfg['blender']['version']}; the clips themselves stay outside git "
             "(`~/workspace/data/half-turn/synthetic/clips/`). Evaluation only: never used for training.", "",
             "**Synthetic players are easier than real ones**: clean renders, no motion blur, no compression, "
             "no crowding or real kits, and a perfectly known camera. Check 2's error is a best case.", "",
             f"- Clips: {summary['clips']} of {cfg['synthetic']['frames']} frames at {cfg['synthetic']['fps']} fps "
             f"({summary['frames']} frames on disk), 1920x1080.",
             f"- Player tracks: {summary['player_tracks']}; player-frames: {summary['player_frames']}, of which "
             f"{summary['usable_player_frames']} are fully in frame and less than 30% covered by a nearer player's box.",
             f"- Player box height: median {summary['box_h_px_median']:.0f} px, 10th to 90th percentile "
             f"{summary['box_h_px_p10_p90'][0]:.0f} to {summary['box_h_px_p10_p90'][1]:.0f} px (GSR medians: 94 to 111 px).",
             f"- True facing, usable frames per 30-degree bin from 0: {', '.join(map(str, bins))}.", "",
             "## Consistency checks", "",
             f"- Facing recomputed from the saved 3D joints matches the saved angle: worst difference "
             f"{worst['facing_recomputed']:.2e} degrees.",
             f"- The projected pelvis lies inside the player's box in {100 * worst['pelvis_in_box']:.1f}% of player-frames.",
             f"- The box's bottom-middle, back-projected to the ground with the saved camera, lands within "
             f"{worst['ground_point_m']:.2f} m of the midpoint of the feet (worst case; boxes fully in frame; "
             "the box bottom is the lowest foot, so a long stride moves it).",
             "- Character heights (median head-top height over all frames, metres): "
             + ", ".join(f"{k} {v:.2f}" for k, v in heights.items())
             + ". Remy's file is in another unit (2.2 times the others) and is scaled to 1.78 m on import.", "",
             "## By move", "", per_anim.to_markdown(index=False, floatfmt=".1f"), ""]
    out = REPO_ROOT / "results" / "synthetic_set.md"
    out.write_text("\n".join(lines))
    (cfg["paths"]["synthetic"] / "check.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--clips", type=int, default=None)
    b.add_argument("--only", default=None)
    sub.add_parser("check")
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.cmd == "build":
        build(cfg, args.clips, args.only)
    else:
        check(cfg)


if __name__ == "__main__":
    main()
