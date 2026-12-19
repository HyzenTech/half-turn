"""v1.1 pipeline (docs/v1.1-plan.md): read the body 0.32 s after the in-reach frame, longer pose window.

    python -m halfturn.v11 init       # own DuckDB: clips; test positions copied from v1.0; validation labels over HTTP
    python -m halfturn.v11 find       # reception candidates on both splits (the test ones must equal v1.0's)
    python -m halfturn.v11 notebook   # -> notebooks/v11_kaggle.ipynb (2D pose on Kaggle, 1.5 s before to 1.0 s after)
    python -m halfturn.v11 smooth     # <kaggle_out>/v11/pose2d/*/*.npz -> table pose2d
    python -m halfturn.v11 cameras    # per-frame camera from the label homography, both splits
    python -m halfturn.v11 lift       # both lifters -> facing; receptions_shape read at contact.delay_s
    python -m halfturn.v11 recheck    # check 3's receptions on this pipeline -> results/v11_recheck.md

Everything runs against configs/base.yaml with v11's changes (config()): its own DuckDB file
(halfturn_v11.duckdb), so the v1.0 tables that check 3 was scored on are never touched, the window's end, and
the reading moment. The recheck is a development number on check 3 (check 3 stays a FAIL); check 3b on
the validation split is the test.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn.utils import REPO_ROOT, load_config


def config() -> dict:
    """configs/base.yaml with the v1.1 pipeline's changes."""
    cfg = copy.deepcopy(load_config())
    v = cfg["v11"]
    cfg["paths"]["duckdb"] = Path(v["duckdb"]).expanduser()
    cfg["window_s"] = {**cfg["window_s"], "after": v["window_after_s"]}
    cfg["orient"] = {**cfg["orient"], "read_delay_s": cfg["contact"]["delay_s"]}
    return cfg


def init(cfg=None):
    from halfturn import db
    cfg = cfg or config()
    v10 = load_config()["paths"]["duckdb"]
    con = db.connect(cfg)
    con.execute(f"ATTACH '{v10}' AS v10 (READ_ONLY)")
    con.execute("CREATE TABLE IF NOT EXISTS positions AS SELECT * FROM v10.positions")
    n = con.execute("SELECT count(DISTINCT clip), count(*) FROM positions").fetchone()
    con.execute("DETACH v10")
    con.close()
    print(f"positions copied from v1.0 (test split): {n[0]} clips, {n[1]} rows")
    for split in cfg["v11"]["splits"]:
        if split != "test":
            db.load(split, cfg)


def find(cfg=None):
    from halfturn import receptions
    from halfturn.db import connect
    cfg = cfg or config()
    receptions.find(cfg)
    v10 = connect(load_config(), read_only=True)
    old = v10.execute("SELECT * FROM candidates ORDER BY candidate_id").df()
    v10.close()
    con = connect(cfg, read_only=True)
    cand = con.execute("SELECT * FROM candidates ORDER BY candidate_id").df()
    con.close()
    test_new = cand[cand["clip"].isin(old["clip"].unique())].reset_index(drop=True)
    pd.testing.assert_frame_equal(test_new, old, check_dtype=False,
                                  obj="test-split candidates (v1.1 vs v1.0: the finder or its config changed)")
    print(f"test-split candidates identical to v1.0 ({len(old)}); new: {len(cand) - len(old)}")


def candidates_by_split(cfg) -> dict[str, list[dict]]:
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    c = con.execute("""SELECT k.candidate_id, k.clip, k.frame, k.track_id, s.split FROM candidates k
                       JOIN clips s USING (clip) ORDER BY k.clip, k.frame""").df()
    con.close()
    return {split: [{"candidate_id": r.candidate_id, "clip": r.clip, "frame": int(r.frame), "track_id": int(r.track_id)}
                    for r in c[c.split == split].itertuples()] for split in cfg["v11"]["splits"]}


def notebook(cfg=None):
    import nbformat as nbf
    from halfturn import notebook_v11 as nb11
    cfg = cfg or config()
    fps = cfg["gsr"]["fps"]
    before, after = round(cfg["window_s"]["before"] * fps), round(cfg["window_s"]["after"] * fps)
    cands = candidates_by_split(cfg)
    nb = nb11.build(cands, {s: cfg["gsr"]["zips"][s] for s in cands}, before, after)
    nbf.validate(nb)
    nbf.write(nb, nb11.NOTEBOOK)
    print(f"wrote {nb11.NOTEBOOK.relative_to(REPO_ROOT)}: {len(nb.cells)} cells; window {before} + {after} frames; "
          + ", ".join(f"{s} {len(c)} candidates" for s, c in cands.items()))


def recheck(cfg=None):
    """Check 3's scored receptions on the v1.1 pipeline: a development number, not a check."""
    from halfturn.db import connect
    from halfturn.review import wilson
    from halfturn.review3 import check3_rows, mcnemar_p
    cfg = cfg or config()
    key = json.loads((cfg["paths"]["data"] / "review3" / "key.json").read_text())
    marks3 = json.loads((cfg["paths"]["review_marks"] / "check3.json").read_text())
    con = connect(cfg, read_only=True)
    sh = con.execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    v10 = connect(load_config(), read_only=True)
    sh10 = v10.execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    v10.close()
    stats = con.execute("""SELECT s.split, count(DISTINCT k.candidate_id) AS candidates,
                                  count(DISTINCT CASE WHEN r.facing_vp IS NOT NULL AND NOT isnan(r.facing_vp)
                                                      THEN k.candidate_id END) AS with_3d,
                                  sum(CASE WHEN r.turning THEN 1 ELSE 0 END) AS turning
                           FROM candidates k JOIN clips s USING (clip) LEFT JOIN receptions_shape r USING (candidate_id)
                           GROUP BY 1 ORDER BY 1""").df()
    con.close()
    within = cfg["review3"]["within_deg"]
    L = ["# v1.1 re-check on check 3's receptions (development set)", "",
         "`python -m halfturn.v11 recheck`. The frozen v1.1 pipeline (2D pose 1.5 s before to 1.0 s after the in-reach "
         f"frame, body read {cfg['contact']['delay_s']} s after it) on the receptions Hafiz scored in check 3. **This "
         "is not a check and does not change check 3, which stays a FAIL at 67% (results/check3.md).** The reading moment "
         "was chosen on these same receptions, so it is optimistic; check 3b on the validation split is the test.", ""]
    rows = {}
    for tag, table in (("v1.0 (as scored)", sh10), ("v1.1", sh)):
        r = pd.DataFrame(check3_rows(key["check3"], marks3, table.to_dict("index")))
        rows[tag] = r
    n = len(rows["v1.1"])
    L += ["| pipeline | VideoPose3D within one arrow | MotionBERT-Lite | 2D | VideoPose3D right, 2D wrong / the reverse | McNemar p |",
          "|---|---:|---:|---:|---:|---:|"]
    for tag, r in rows.items():
        h = {m: int((r[f"err_{m}"] <= within).sum()) for m in ("vp", "mb", "2d")}
        lo, hi = wilson(h["vp"], len(r))
        b = int(((r.err_vp <= within) & (r.err_2d > within)).sum())
        c = int(((r.err_vp > within) & (r.err_2d <= within)).sum())
        L.append(f"| {tag} | {h['vp']} of {len(r)} ({100 * h['vp'] / len(r):.0f}%, {100 * lo:.0f}-{100 * hi:.0f}%) | "
                 f"{h['mb']} | {h['2d']} | {b} / {c} | {mcnemar_p(b, c):.3f} |")
    r = rows["v1.1"].join(sh[["turning"]], on="candidate_id")
    f = r.turning.astype(bool)
    hit = r.err_vp <= within
    no_angle = int(rows["v1.1"].err_vp.isna().sum())
    L += ["", f"{no_angle} of the {n} have no v1.1 angle (no camera calibration at the new reading frame) and count as "
          "misses above; the rule was not changed for them.", "", f"Turning flag ({cfg['contact']['turning_deg']} deg over {cfg['contact']['turning_span_frames']} frames): "
          f"{int(f.sum())} of {n} flagged; within one arrow {int(hit[f].sum())} of {int(f.sum())} flagged and "
          f"{int(hit[~f].sum())} of {int((~f).sum())} not flagged.", "",
          "## The run", ""]
    run = cfg["paths"]["kaggle_out"] / cfg["v11"]["kaggle_run"]
    if (run / "summary.json").exists():
        summ = json.loads((run / "summary.json").read_text())
        rep = {s_: json.loads((run / "pose2d" / s_ / "pose2d.json").read_text()) for s_ in cfg["v11"]["splits"]}
        L += [f"2D pose on Kaggle (private notebook {cfg['v11']['kaggle_kernel']}, GPU T4): {summ['minutes']} min in all, "
              f"{summ['out_mb']} MB of keypoints pulled back (no frames). Window {rep['test']['window'][0]} frames before to "
              f"{rep['test']['window'][1]} after the in-reach frame; "
              + "; ".join(f"{s_} {r_['poses']} poses ({1000 * r_['seconds_per_pose']:.0f} ms each)" for s_, r_ in rep.items())
              + ". Smoothing and both lifters ran on the laptop CPU.", ""]
    L += ["| split | candidates | with a 3D angle | turning |", "|---|---:|---:|---:|"]
    for s in stats.itertuples():
        L.append(f"| {s.split} | {s.candidates} | {s.with_3d} | {int(s.turning)} |")
    L += ["", "One reviewer, who is also the builder's client.", ""]
    (REPO_ROOT / "results" / "v11_recheck.md").write_text("\n".join(L))
    print("\n".join(L))


def main(argv=None):
    from halfturn import orient, smooth
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("init", "find", "notebook", "smooth", "cameras", "lift", "recheck"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    cfg = config()
    {"init": lambda: init(cfg), "find": lambda: find(cfg), "notebook": lambda: notebook(cfg),
     "smooth": lambda: smooth.load(cfg, run=cfg["v11"]["kaggle_run"]), "cameras": lambda: orient.gsr_cameras(cfg),
     "lift": lambda: orient.gsr_lift(cfg, tag="gsr_v11"), "recheck": lambda: recheck(cfg)}[a.cmd]()


if __name__ == "__main__":
    main()
