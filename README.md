# Half-Turn

> **Work in progress (checks 1 to 4 and 6 done; the report is a first draft at STOP 4).** Not ready to use.

When a player gets the ball, is his body open to the pitch or closed to it? Coaches ask this every
week, and today staff answer it by tagging video by hand. Half-Turn measures it from broadcast video:

1. Find each reception.
2. Estimate the receiver's 2D pose (RTMPose) and lift it to 3D (VideoPose3D, the main lifter; MotionBERT-Lite
   is run beside it).
3. Turn the skeleton into pitch coordinates with the camera calibration.
4. Measure the angle between body facing and the line to the opponent's goal, 0.32 s after the ball
   comes within reach (v1.1).

The result is open (under 60 degrees), half-turned (60 to 120) or closed (over 120). The 2D
shoulder-line angle is the baseline the 3D method must beat.

## Checks

Pass lines were set before each check ran; every review was blind to the tool's output and scored once.
One reviewer (Hafiz), who is also the builder's client. Details: [results/checks.md](results/checks.md).

| # | question | result | pass line | |
|---|---|---|---|---|
| 1 | Is the 2D pose usable? | 96% usable in close shots (48 of 50; wide 84%) | at least 80% close | **PASS** |
| 2 | Is the angle right where the truth is known? (synthetic Blender set) | 3D error 7.6 deg (VideoPose3D), 2D 22.1 deg | 3D under 30 deg and lower than 2D | **PASS** (best case: synthetic players are easier) |
| 3 | Would a coach agree? (v1.0, test split) | VideoPose3D within one arrow on 81 of 121 (67%); 2D 57% | at least 75%, and beats 2D | **FAIL** (stays on record) |
| 3b | Would a coach agree? (v1.1, validation split, unseen matches) | VideoPose3D within one arrow on 94 of 120 (78%, 95% interval 70-85%); 2D 73% | at least 75%, and beats 2D | **PASS** (3D vs 2D not significant: McNemar p = 0.42) |
| 4 | Does it find the receptions? | recall 112 of 112 (100%, 95% interval 97-100%) on 20 clips | at least 80% | **PASS** |
| 6 | Does 3D pose tell actions apart better than 2D? (pass, shot, challenge, run; test matches unseen) | macro-F1 1D CNN: 3D 0.483, 2D 0.523; difference -0.041 (95% interval -0.149 to +0.060); majority 0.117 | 3D above 2D with the interval above 0, and 0.15 over majority | **FAIL** (no detectable gain from 3D) |
| 5 | Is it fast enough? | not run yet (Phase 6) | under 3 min per 30 s clip | |

Check 3 failed because v1.0 read the body too early (the first frame the ball is in reach, about 2 m
before the touch). v1.1 reads it 0.32 s later; that rule was chosen on check 3's receptions and
frozen, then tested on check 3b ([docs/v1.1-plan.md](docs/v1.1-plan.md)). Both results are reported.

Check 6 is the action classifier ([docs/classifier-plan.md](docs/classifier-plan.md), [results/check6.md](results/check6.md)):
Hafiz labelled 530 windows blind, 278 of them one of the four actions; trained on 3 matches, settings chosen on 3,
tested once on 3 more. 3D pose did not beat 2D.

## Layout

| Path | What |
|---|---|
| `halfturn/` | the package: GSR labels and coverage, DuckDB, reception finder, 2D pose and smoothing, review screen, notebook builders, synthetic set |
| `blender/build_synthetic.py` | builds and renders one synthetic clip inside Blender (run by `halfturn.synthetic`) |
| `configs/base.yaml` | paths (data lives in `~/workspace/data/half-turn/`, outside git) and the defaults |
| `notebooks/` | the heavy work runs on Kaggle: `phase0_kaggle.ipynb` (setup, smoke test), `phase1_kaggle.ipynb` (2D pose in reception windows, review videos), `v11_kaggle.ipynb` (v1.1: longer pose window, test and validation splits), `actions_kaggle.ipynb` (classifier windows, all splits) |
| `docs/data-terms.md` | data and model licences and how they are used |
| `docs/v1.1-plan.md` | why check 3 failed, what v1.1 changed, and how check 3b tested it |
| `docs/classifier-plan.md` | the action classifier: does 3D pose tell pass, shot, challenge and run apart better than 2D? |
| `results/` | phase reports, the check results (`checks.md` summarises them), coverage table, synthetic set summary |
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
.venv/bin/python -m halfturn.miss3           # check 3 miss analysis, v1.1 rule on check 3 -> results/check3_misses.md, v11_dev.md
.venv/bin/python -m halfturn.v11 init|find|notebook|smooth|cameras|lift|recheck   # v1.1 pipeline (own DuckDB)
.venv/bin/python -m halfturn.pack3b            # check 3b blind pack on the validation split (outside git)
.venv/bin/python -m halfturn.review3b serve    # check 3b review screen at http://127.0.0.1:8767
.venv/bin/python -m halfturn.review3b score    # check 3b, scored once -> results/check3b.md
.venv/bin/python -m halfturn.actions init       # action classifier: own DuckDB; train-split labels over HTTP
.venv/bin/python -m halfturn.actions find       # pass/shot/challenge/run candidates from the labels -> results/actions_candidates.md
.venv/bin/python -m halfturn.pack_actions       # labelling pack (outside git); the finder's guess never reaches the page
.venv/bin/python -m halfturn.label_actions serve   # labelling screen at http://127.0.0.1:8768
.venv/bin/python -m halfturn.notebook_actions   # Kaggle notebook: 2D pose in the pack's windows (train, validation, test)
python -m halfturn.label_actions freeze --note "..."   # freeze the labels (STOP C2)
python -m halfturn.train_actions features   # check 6 features from the frozen labels
python -m halfturn.train_actions select     # train, choose settings on validation (STOP C3)
python -m halfturn.train_actions verify     # saved weights give the validation scores back
python -m halfturn.train_actions test       # check 6, once, on the test split (results/check6.md)
python -m halfturn.report halves           # each clip's half, from its label file (once)
python -m halfturn.report build            # one report per club and match -> build/reports/ (git-ignored)
.venv/bin/python -m halfturn.actions lift       # Kaggle keypoints smoothed, both lifters on CPU -> lift/actions_pose3d.npz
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
