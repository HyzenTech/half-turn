# Half-Turn

> **Work in progress (Phase 3 of 6).** Not ready to use.

When a player gets the ball, is his body open to the pitch or closed to it? Coaches ask this every
week, and today staff answer it by tagging video by hand. Half-Turn measures it from broadcast video:

1. Find each reception.
2. Estimate the receiver's 2D pose (RTMPose) and lift it to 3D (MotionBERT-Lite).
3. Turn the skeleton into pitch coordinates with the camera calibration.
4. Measure the angle between body facing and the line to the opponent's goal.

The result is open (under 60 degrees), half-turned (60 to 120) or closed (over 120). The 2D
shoulder-line angle is the baseline the 3D method must beat.

## Layout

| Path | What |
|---|---|
| `halfturn/` | the package: GSR labels and coverage, DuckDB, reception finder, 2D pose and smoothing, review screen, notebook builders, synthetic set |
| `blender/build_synthetic.py` | builds and renders one synthetic clip inside Blender (run by `halfturn.synthetic`) |
| `configs/base.yaml` | paths (data lives in `~/workspace/data/half-turn/`, outside git) and the defaults |
| `notebooks/` | the heavy work runs on Kaggle: `phase0_kaggle.ipynb` (setup, smoke test), `phase1_kaggle.ipynb` (2D pose in reception windows, review videos) |
| `docs/data-terms.md` | data and model licences and how they are used |
| `results/` | Phase 0 report, coverage table, synthetic set summary |
| `tests/` | `pytest` |

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m halfturn.coverage      # GSR coverage table from label files only
.venv/bin/python -m halfturn.notebook      # rebuild the Kaggle notebook after changing halfturn/
.venv/bin/python -m halfturn.db load           # test-split labels -> DuckDB (outside git)
.venv/bin/python -m halfturn.receptions find   # reception candidates
.venv/bin/python -m halfturn.notebook_phase1   # Kaggle notebook: 2D pose in each candidate's window
.venv/bin/python -m halfturn.smooth load       # Kaggle pose results -> DuckDB, smoothed
.venv/bin/python -m halfturn.review serve      # check 4 review screen at http://127.0.0.1:8765
.venv/bin/python -m halfturn.review score      # check 4 -> results/check4.md
.venv/bin/python -m halfturn.orient cameras    # Phase 2: per-frame camera from the labels' homography
.venv/bin/python -m halfturn.orient lift       # both 3D lifters (pose env), facing, body shape -> DuckDB
.venv/bin/python -m halfturn.orient synthetic  # the same on the synthetic set (after halfturn.pose_frames)
.venv/bin/python -m halfturn.check2            # check 2 -> results/check2.md, results/phase2_soccernet.md
.venv/bin/python -m halfturn.drawings3d        # 10 receptions, 3D against 2D (private, outside git)
.venv/bin/python -m halfturn.pack3             # Phase 3: blind review pack for checks 1 and 3 (outside git)
.venv/bin/python -m halfturn.review3 serve     # blind review screen at http://127.0.0.1:8766
.venv/bin/python -m halfturn.review3 score     # checks 1 and 3, scored once -> results/check1.md, check3.md
.venv/bin/python -m halfturn.synthetic build   # render check 2's clips with Blender (configs/base.yaml: blender.exe)
.venv/bin/python -m halfturn.synthetic check   # consistency checks -> results/synthetic_set.md
```

The synthetic build needs Blender 5.3 and the Mixamo files listed in
`~/workspace/data/half-turn/synthetic/mixamo/MANIFEST.md`, which are not in this repo (Mixamo's terms
do not allow sharing them). Every random choice comes from the config's seed, so a rebuild gives the
same clips and angles.

## Data

The project uses SoccerNet Game State Reconstruction (research use only; no video or frames are ever
in this repo or on a public page). The angle check (check 2) uses a synthetic set made in Blender with
Mixamo characters, where the true body facing and the camera are known exactly. See
[docs/data-terms.md](docs/data-terms.md).
