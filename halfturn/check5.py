"""Check 5: is it fast enough? One 30 s clip, end to end, on the laptop's RTX 4050 (configs/base.yaml check5).

    python -m halfturn.check5 fetch     # once: the pre-registered clip (and the busiest one) to <data>/check5/, not timed
    python -m halfturn.check5 run       # once: time both clips -> results/check5.md, results/check5.json

Each clip runs in its own scratch DuckDB under <data>/check5/, so the v1.0 and v1.1 databases are never touched.
The stages are the real pipeline's own functions, in order: labels -> positions, reception finder, 2D pose
(halfturn.pose2d in the GPU pose env), smoothing, cameras, both lifters + facing + body shape (GPU), and the
report pages. The first run is the result: model loading is counted and there is no warm-up. As a check that the
laptop run is the same pipeline, the clip's candidates and body shapes are compared with the v1.1 database.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn.utils import REPO_ROOT

RESULT_MD = REPO_ROOT / "results" / "check5.md"
RESULT_JSON = REPO_ROOT / "results" / "check5.json"


def cfg5():
    from halfturn.v11 import config
    cfg = config()
    cfg["paths"]["pose_python"] = cfg["paths"]["models"] / "poseenv_gpu" / "bin" / "python"
    return cfg


def work_dir(cfg) -> Path:
    return cfg["paths"]["data"] / "check5"


def busiest_test_clip(cfg) -> str:
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    clip = con.execute("""SELECT k.clip FROM candidates k JOIN clips c USING (clip) WHERE c.split = 'test'
                          GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1""").fetchone()[0]
    con.close()
    return clip


def median_test_clip(cfg) -> str:
    """The pre-registered rule: sort the test clips by (candidates, name) and take the middle one."""
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    d = con.execute("""SELECT k.clip, count(*) AS n FROM candidates k JOIN clips c USING (clip) WHERE c.split = 'test'
                       GROUP BY 1 ORDER BY n, clip""").fetchall()
    con.close()
    return d[len(d) // 2][0]


def fetch(cfg, clip: str) -> Path:
    """Copy one clip's label file and frames out of the remote test.zip into a small local zip (stored, not re-encoded)."""
    from halfturn.remote_zip import open_remote_zip
    out = work_dir(cfg) / f"{clip}.zip"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    z = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"]["test"])
    names = [n for n in z.namelist() if n.startswith(clip + "/") and not n.endswith("/")]
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as w:
        for n in names:
            w.writestr(n, z.read(n))
    tmp.rename(out)
    print(f"{clip}: {len(names)} files, {out.stat().st_size / 1e6:.0f} MB -> {out}")
    return out


def run_clip(cfg0, clip: str) -> dict:
    """Time the whole pipeline on one clip in a scratch DuckDB; returns stage seconds and a comparison with v1.1."""
    import copy

    from halfturn import db, orient, receptions, smooth
    from halfturn.report import receptions as report_receptions, skeletons, team_data
    from halfturn.report_page import render
    cfg = copy.deepcopy(cfg0)
    wd = work_dir(cfg) / clip
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    cfg["paths"]["duckdb"] = wd / "check5.duckdb"
    cfg["paths"]["kaggle_out"] = wd / "runs"
    tag = f"check5_{clip}"
    fps = cfg["gsr"]["fps"]
    before, after = round(cfg["window_s"]["before"] * fps), round(cfg["window_s"]["after"] * fps)
    zpath = work_dir(cfg) / f"{clip}.zip"
    stages, t_all = {}, time.perf_counter()

    def stage(name, fn):
        t = time.perf_counter()
        out = fn()
        stages[name] = round(time.perf_counter() - t, 2)
        print(f"  {name}: {stages[name]} s", flush=True)
        return out

    def load_labels():
        with zipfile.ZipFile(zpath) as z:
            pos = db.positions_frame(json.loads(z.read(f"{clip}/Labels-GameState.json")))
        clips = pd.read_csv(cfg["paths"]["gsr_summaries"] / "clips.csv")
        con = db.connect(cfg)
        con.execute("CREATE OR REPLACE TABLE clips AS SELECT * FROM clips")
        con.execute("CREATE OR REPLACE TABLE positions AS SELECT * FROM pos")
        con.close()

    def pose2d():
        cand = stage_cands()
        cj = wd / "candidates.json"
        cj.write_text(json.dumps(cand))
        m = cfg["paths"]["models"]
        out = cfg["paths"]["kaggle_out"] / "check5" / "pose2d" / "test"
        r = subprocess.run([str(cfg["paths"]["pose_python"]), "-W", "ignore", "-m", "halfturn.pose2d", "--zip", str(zpath),
                            "--candidates", str(cj), "--before", str(before), "--after", str(after),
                            "--mmpose-root", str(m / "mmpose"), "--pose-ckpt", str(m / "ckpt" / "rtmpose-m.pth"),
                            "--out", str(out)], cwd=REPO_ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("2D pose failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        return json.loads((out / "pose2d.json").read_text())

    def stage_cands():
        con = db.connect(cfg, read_only=True)
        c = con.execute("SELECT candidate_id, clip, frame, track_id FROM candidates ORDER BY frame").df()
        con.close()
        return [{"candidate_id": r.candidate_id, "clip": r.clip, "frame": int(r.frame), "track_id": int(r.track_id)}
                for r in c.itertuples()]

    def cameras():
        with zipfile.ZipFile(zpath) as z:
            orient.gsr_cameras(cfg, zips={"test": z})

    def report():
        r = report_receptions(cfg)
        sk = skeletons(cfg, tag)
        pages = []
        for g in sorted(r.game_id.unique()):
            for c in sorted(r[r.game_id == g].club.unique()):
                pages.append(render(team_data(r, g, c, sk)))
        for i, p in enumerate(pages):
            (wd / f"report_{i}.html").write_text(p)
        return len(pages)

    stage("labels to positions", load_labels)
    stage("reception finder", lambda: receptions.find(cfg))
    rep2d = stage("2D pose (GPU)", pose2d)
    stage("smoothing", lambda: smooth.load(cfg, run="check5"))
    stage("cameras", cameras)
    stage("lifting, facing, body shape (GPU)", lambda: orient.gsr_lift(cfg, tag=tag))
    n_pages = stage("report pages", report)
    total = round(time.perf_counter() - t_all, 2)

    # the same pipeline? compare with the v1.1 database (2D pose there ran on a Kaggle T4)
    from halfturn.db import connect
    new = connect(cfg, read_only=True).execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    v11 = connect(cfg0, read_only=True).execute("SELECT * FROM receptions_shape WHERE clip = ?", [clip]).df() \
        .set_index("candidate_id")
    both = new.index.intersection(v11.index)
    a, b = new.loc[both], v11.loc[both]
    d = np.abs(((a.facing_vp - b.facing_vp) + 180) % 360 - 180)
    return {"clip": clip, "candidates": len(new), "candidates_v11": len(v11), "same_candidates": set(new.index) == set(v11.index),
            "with_3d": int(new.facing_vp.notna().sum()), "poses_2d": rep2d["poses"], "device_2d": rep2d["device"],
            "frames_decoded": sum(c["frames_decoded"] for c in rep2d["clips"].values()),
            "same_shape_vp": int((a.shape_vp == b.shape_vp).sum()), "compared": len(both),
            "facing_vp_diff_deg_median": round(float(np.nanmedian(d)), 2) if len(d) else None,
            "facing_vp_diff_deg_max": round(float(np.nanmax(d)), 2) if len(d) else None,
            "report_pages": n_pages, "stages_s": stages, "total_s": total}


def hardware(cfg) -> dict:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor())
    tv = subprocess.run([str(cfg["paths"]["pose_python"]), "-W", "ignore", "-c",
                         "import torch, mmpose; print(torch.__version__, mmpose.__version__)"],
                        capture_output=True, text=True).stdout.strip()
    return {"gpu": gpu, "cpu": cpu, "pose_env": tv, "platform": platform.platform()}


def write(res: dict, cfg) -> None:
    c5 = cfg["check5"]
    main, worst = res["clips"]
    ok = main["total_s"] < c5["pass_line_s"]
    L = ["# Check 5: is it fast enough to use?", "",
         f"**Result: {'PASS' if ok else 'FAIL'}.** One 30-second clip ({main['clip']}, {main['candidates']} reception candidates) "
         f"went from its label file and frames on disk to its report pages in **{main['total_s']:.0f} s** on the laptop's "
         f"RTX 4050, against a pass line of under {c5['pass_line_s']} s (3 minutes).", "",
         f"Pre-registered in configs/base.yaml check5 on {res['date']} before any timing: the clip rule ({c5['clip_rule']}), "
         "what is timed, one cold run (model loading counted, no warm-up) and the pass line. Hafiz chose the RTX 4050 at STOP 6a.", "",
         f"Hardware: {res['hardware']['gpu']}; CPU {res['hardware']['cpu']}; WSL2 ({res['hardware']['platform']}); pose env "
         f"torch and MMPose {res['hardware']['pose_env']}.", "",
         "| stage | " + " | ".join(f"{r['clip']} ({r['candidates']} candidates)" for r in res["clips"]) + " |",
         "|---|" + "---:|" * len(res["clips"])]
    for s in main["stages_s"]:
        L.append(f"| {s} | " + " | ".join(f"{r['stages_s'][s]:.1f} s" for r in res["clips"]) + " |")
    L.append("| **total** | " + " | ".join(f"**{r['total_s']:.1f} s**" for r in res["clips"]) + " |")
    L += ["", f"The second column is the test clip with the most candidates, timed right after as a worst case; it is "
          "described only and not part of the pass.", "",
          "## Is it the same pipeline?", "",
          "The laptop run used the real pipeline's functions in a scratch database. Against the v1.1 database "
          "(where the 2D pose ran on a Kaggle T4):", ""]
    for r in res["clips"]:
        L.append(f"- {r['clip']}: {r['candidates']} candidates ({'the same' if r['same_candidates'] else 'NOT the same'} "
                 f"as v1.1's {r['candidates_v11']}); {r['poses_2d']} 2D poses on {r['device_2d']}; body shape (VideoPose3D) "
                 f"the same on {r['same_shape_vp']} of {r['compared']}; facing differs by a median "
                 f"{r['facing_vp_diff_deg_median']} degrees (largest {r['facing_vp_diff_deg_max']}).")
    L += ["", "## Reading it", "",
          "- The time is for a clip whose labels already give the players, ball and pitch positions (SoccerNet GSR). "
          "Own-video mode (v1.2) would add a detector, a tracker and a pitch calibration, which are not timed here.",
          "- Fetching the clip is not counted. Model loading is: a second run in the same session would be faster.",
          "- One run per clip, so the times carry run-to-run noise of a few seconds.", ""]
    RESULT_MD.write_text("\n".join(L))
    RESULT_JSON.write_text(json.dumps(res, indent=1))
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "run"])
    a = ap.parse_args(argv)
    cfg = cfg5()
    clip = cfg["check5"]["clip"]
    assert median_test_clip(cfg) == clip, "the pre-registered clip no longer matches its rule"
    clips = [clip, busiest_test_clip(cfg)]
    if a.cmd == "fetch":
        for c in clips:
            fetch(cfg, c)
        return
    if RESULT_JSON.exists():
        raise SystemExit(f"{RESULT_JSON.relative_to(REPO_ROOT)} exists: check 5 is timed once (configs/base.yaml check5.runs)")
    import datetime as dt
    out = {"date": dt.date.today().isoformat(), "hardware": hardware(cfg), "clips": []}
    for c in clips:
        print(f"timing {c} ...", flush=True)
        out["clips"].append(run_clip(cfg, c))
    write(out, cfg)


if __name__ == "__main__":
    main()
