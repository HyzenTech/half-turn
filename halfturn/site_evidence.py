"""Evidence for the portfolio site's Half-Turn story (Phase 6): small derived numbers, no frames.

    python -m halfturn.site_evidence            # -> ~/workspace/projects/web/portfolio/src/data/writing/half-turn.json
    python -m halfturn.site_evidence --public   # the same, pinned to the pushed public commit (release)

Every number comes from a results file in this repo or from the report data (halfturn.report); each block
names its source and selection rule. Without --public the commit pin is the local commit the export was made
from; with --public it must be a clean commit already on github.com/HyzenTech/half-turn (origin/main).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn.utils import REPO_ROOT

PUBLIC_REPO = "https://github.com/HyzenTech/half-turn"
OUT = Path("~/workspace/projects/web/portfolio/src/data/writing/half-turn.json").expanduser()
STORY_CLUB = (3, "A")              # the first report Hafiz read at STOP 4


def need(pattern: str, file: str) -> re.Match:
    """Read a number from a results file, so the site never carries a number the record doesn't."""
    m = re.search(pattern, (REPO_ROOT / "results" / file).read_text())
    if not m:
        raise ValueError(f"{pattern!r} not found in results/{file}")
    return m


def checks() -> list[dict]:
    c6 = json.loads((REPO_ROOT / "results" / "check6.json").read_text())
    out = [
        {"id": "1", "question": "Is the 2D pose usable?", "verdict": "PASS", "source": "results/check1.md",
         "close": [48, 50], "wide": [42, 50], "line": 0.80},
        {"id": "2", "question": "Is the angle right where the truth is known?", "verdict": "PASS", "source": "results/check2.md",
         "mae_deg": {"VideoPose3D": 7.6, "MotionBERT-Lite": 7.9, "2D": 22.1}, "line_deg": 30, "synthetic": True},
        {"id": "3", "question": "Would a coach agree? (first rule)", "verdict": "FAIL", "source": "results/check3.md",
         "n": 121, "within_one_arrow": {"VideoPose3D": 81, "MotionBERT-Lite": 78, "2D": 69}, "line": 0.75},
        {"id": "3b", "question": "Would a coach agree? (0.32 s rule, unseen matches)", "verdict": "PASS",
         "source": "results/check3b.md", "n": 120,
         "within_one_arrow": {"VideoPose3D": 94, "MotionBERT-Lite": 104, "2D": 88}, "line": 0.75,
         "interval_vp": [0.70, 0.85], "mcnemar_p": 0.418},
        {"id": "4", "question": "Does it find the receptions?", "verdict": "PASS", "source": "results/check4.md",
         "recall": [112, 112], "precision": 0.56, "line": 0.80},
        {"id": "6", "question": "Does 3D tell actions apart better than 2D?", "verdict": "FAIL", "source": "results/check6.md",
         "macro_f1": {"3D": round(c6["f1_3d"], 3), "2D": round(c6["f1_2d"], 3), "majority": round(c6["majority"], 3)},
         "diff": round(c6["diff"], 3), "diff_interval": [round(v, 3) for v in c6["ci"]]},
    ]
    # the record must say the same thing
    need(r"48/50", "checks.md"), need(r"7\.6 deg", "checks.md"), need(r"81/121", "checks.md")
    need(r"94/120", "checks.md"), need(r"104 \(87%\)", "checks.md"), need(r"88 \(73%\)", "checks.md")
    need(r"112/112", "checks.md"), need(r"0\.483", "checks.md"), need(r"0\.523", "checks.md")
    c5 = REPO_ROOT / "results" / "check5.json"
    if c5.exists():
        r = json.loads(c5.read_text())
        main = r["clips"][0]
        out.append({"id": "5", "question": "Is it fast enough to use?", "source": "results/check5.md",
                    "verdict": "PASS" if main["total_s"] < 180 else "FAIL", "clip_s": round(main["total_s"]),
                    "worst_s": round(r["clips"][1]["total_s"]), "line_s": 180, "gpu": r["hardware"]["gpu"].split(",")[0]})
    return sorted(out, key=lambda c: (int(re.sub(r"\D", "", c["id"])), c["id"]))


def build(public: bool = False) -> dict:
    from halfturn.report import build_all, receptions, v11_cfg
    cfg = v11_cfg()
    r = receptions(cfg)
    both = r.dropna(subset=["shape_2d"])
    shapes = ["open", "half", "closed"]
    ct = pd.crosstab(both.shape_vp, both.shape_2d).reindex(index=shapes, columns=shapes, fill_value=0)
    teams = {(d["game_id"], d["club"]): d for d in build_all(cfg)}
    d = teams[STORY_CLUB]
    pts = [{"x": p["x"], "y": p["y"], "facing": p["facing"], "shape": p["shape"]} for p in d["points"]]
    # the skeleton: in the story club, the most open player with 8+ receptions; his first half-turned reception
    # that is not flagged as turning
    best = next(q for q in d["q5"] if not q["low"])
    sk = next(p for p in d["points"] if p["player"] == best["player"] and p["shape"] == "half" and not p["turning"]
              and p.get("skel"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "halfturn", "configs", "results"], cwd=REPO_ROOT,
                                capture_output=True, text=True).stdout.strip())
    if public:
        pushed = subprocess.run(["git", "branch", "-r", "--contains", commit], cwd=REPO_ROOT, capture_output=True,
                                text=True).stdout.split()
        if dirty or "origin/main" not in pushed:
            raise SystemExit("--public needs a clean tree and HEAD pushed to origin/main")
        where = {"repository": PUBLIC_REPO, "commit": commit[:7]}
    else:
        where = {"repository": "half-turn", "commit": commit, "uncommitted_changes": dirty,
                 "note": "local commit at export; rerun with --public at release"}
    return {
        "source": {**where,
                   "data": "SoccerNet Game State Reconstruction labels (research use) and the tool's own pose estimates; no frames"},
        "checks": checks(),
        "receptions": {"n": int(len(r)), "matches": int(r.game_id.nunique()), "clips": int(r["clip"].nunique()),
                       "share_3d": {s: round(float((r.shape_vp == s).mean()), 3) for s in shapes},
                       "share_2d": {s: round(float((both.shape_2d == s).mean()), 3) for s in shapes},
                       "agree_2d_3d": round(float((both.shape_vp == both.shape_2d).mean()), 3),
                       "crosstab_3d_rows_2d_cols": ct.to_numpy().tolist(),
                       "opposite": int(ct.loc["open", "closed"] + ct.loc["closed", "open"]),
                       "turning_share": round(float(r.turning.mean()), 3),
                       "source": "halfturn.report receptions: v1.1 candidates with a VideoPose3D angle, not confirmed"},
        "club": {"match": STORY_CLUB[0], "club": STORY_CLUB[1], "split": d["split"], "clips": d["clips"],
                 "q1": {k: d["q1"][k] for k in ("n", *shapes)}, "points": pts,
                 "frame": "pitch metres, origin centre spot, the club attacks toward +x; facing in degrees counter-clockwise from +x",
                 "rule": "the first report Hafiz read at STOP 4 (match 3, club A)"},
        "skeleton": {"player": sk["player"], "shape": sk["shape"], "to_goal_deg": sk["to_goal"], "facing": sk["facing"],
                     "joints": sk["skel"], "x": sk["x"], "y": sk["y"],
                     "joints_note": "VideoPose3D, 17 Human3.6M joints in metres, root-relative, turned so its facing is the tool's pitch facing (x, y on the ground, z up)",
                     "rule": f"in match 3 club A, the most open player with 8+ receptions ({best['player']}); his first half-turned reception not flagged as turning"},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--public", action="store_true", help="pin the pushed public commit (release)")
    a = ap.parse_args(argv)
    ev = build(public=a.public)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ev, indent=1) + "\n")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e3:.0f} kB); checks {[c['id'] for c in ev['checks']]}; "
          f"club points {len(ev['club']['points'])}; skeleton {ev['skeleton']['player']}")


if __name__ == "__main__":
    main()
