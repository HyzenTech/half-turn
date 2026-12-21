# Half-Turn

> **Version 1 (v1), December 2026.** Built and checked on SoccerNet broadcast clips only. Two of its
> checks failed and are kept on record: read the [limitations](#limitations-read-before-use) before
> using its numbers. Own-video mode (a fixed camera you film yourself) is planned for v1.2.

"Receive on the half-turn" and "open your body to the pitch" are core coaching ideas: a player who
receives open can play forward on his first touch. Coaches ask about it every week, but checking it
means watching video and tagging every reception by hand, so it is rarely done for more than a few
players.

Half-Turn measures it from broadcast video. For each time a player receives the ball it estimates
which way his body faces on the pitch and calls the reception **open** (under 60 degrees from the line
to the goal he attacks), **half-turned** (60 to 120) or **closed** (over 120). It shows the answers as a
report per club and match:

| | Coach's question | What the report shows |
|---|---|---|
| Q1 | How often does he receive open, half-turned or closed? | shares with n, and a pitch with one arrow per reception |
| Q2 | Where on the pitch does he receive closed? | the same split by thirds of the pitch |
| Q3 | Does pressure close him? | the split by distance to the nearest opponent: under 3 m, 3 to 6 m, over 6 m |
| Q4 | Show me the moment | a 3D skeleton of any reception that you can turn, beside its arrow on the pitch |
| Q5 | How does he compare with teammates? | the club's players ranked by open share, greyed under 8 receptions |

A picker switches each report between the whole club, one player and one clip. Every report ends
with a "how sure" line and a weak-spots footer.

What it does not claim: a closed reception is not a mistake (shielding near the touchline is often
right), it does not grade players, and its angles are estimates with a measured error, not truth.

The research question under the tool: **does lifting the pose to 3D tell you more than the flat 2D
image?** A broadcast camera looks down from high and to the side, so a player's shoulders in the
image do not show which way he faces on the pitch. Half-Turn lifts the 2D pose to 3D, turns it into
pitch coordinates with the camera calibration, and only then measures the angle. The 2D shoulder
line, projected with the same calibration, is the baseline 3D has to beat.

## The checks

Each pass line was written before the check ran, and each blind review was scored once. One reviewer
(Hafiz), who is also the builder's client. Full record: [results/checks.md](results/checks.md); what
the results mean: [results/final.md](results/final.md).

| # | Question | Result | Pass line | |
|---|---|---|---|---|
| 1 | Is the 2D pose usable? | 96% usable in close shots (48 of 50); wide shots 84% | at least 80% in close shots | **PASS** |
| 2 | Is the angle right where the truth is known? (synthetic Blender players) | 3D error 7.6 degrees (VideoPose3D), 2D 22.1 | 3D under 30 degrees and lower than 2D | **PASS**, a best case: synthetic players are easier than real ones |
| 3 | Would a coach agree? (first reading rule) | 3D within one of 8 arrows on 81 of 121 (67%); 2D 57% | at least 75%, and beats 2D | **FAIL**, kept on record |
| 3b | Would a coach agree? (0.32 s rule, unseen matches) | 3D within one arrow on 94 of 120 (78%, 95% interval 70 to 85%); 2D 73% | the same | **PASS**, but 3D's lead over 2D is not significant (p = 0.42) |
| 4 | Does it find the receptions? | recall 112 of 112 (100%) on 20 clips; precision 56% | recall at least 80% | **PASS** |
| 5 | Is it fast enough to use? | 30 s for one 30 s clip on a laptop RTX 4050, labels and frames to report (busiest test clip 31 s) | under 3 minutes per 30 s clip | **PASS** |
| 6 | Does 3D pose tell actions apart better than 2D? (pass, shot, challenge, run) | macro-F1 3D 0.483, 2D 0.523; difference -0.041 (95% interval -0.149 to +0.060) | 3D above 2D with the interval above 0 | **FAIL**: no gain from 3D found |

Check 3 failed because the first rule read the body too early: at the first frame the ball came
within reach, about 2 m before the touch, while players were still turning. The rule now reads the
body 0.32 s later. That delay was chosen on check 3's own receptions, so it was frozen and tested on
receptions from three other matches (check 3b). The plan for that change is
[docs/v1.1-plan.md](docs/v1.1-plan.md). Check 6 is the action classifier, a side question from the
same pose data ([docs/classifier-plan.md](docs/classifier-plan.md)).

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m halfturn.app           # local app: http://127.0.0.1:8769
```

The app lists the 12 match/club reports. Inside each one, pick the whole club, a player or a clip,
and turn any reception's skeleton. It runs on Python's own web server, listens on 127.0.0.1 only and
needs nothing beyond `requirements.txt`. It reads the pipeline's results from
`~/workspace/data/half-turn/` (outside git; see [Rebuild from scratch](#rebuild-from-scratch)).

```bash
.venv/bin/python -m halfturn.report build  # the same reports as files: build/reports/
.venv/bin/python -m halfturn.demo          # static demo, no video frames: build/demo/
```

## How it works

1. **Players and ball** come from SoccerNet's own labelled boxes and tracks, so detection errors do
   not mix into the orientation result.
2. **Receptions:** a candidate is a moment the ball comes within reach of a player (1.5 m) and slows.
   The finder misses almost none (check 4) but about 44% of its candidates are not receptions; the
   reports use all candidates with a 3D angle (1,001 in 6 matches), not only confirmed ones.
3. **2D pose:** RTMPose (MMPose) on each player crop, from 1.5 s before to 1.0 s after the reception,
   smoothed over time. It runs on a Kaggle GPU; the laptop keeps only the keypoints.
4. **3D pose:** VideoPose3D (MMPose) lifts each window to a root-relative 3D skeleton. MotionBERT-Lite
   runs beside it for comparison.
5. **Pitch facing:** the camera is solved per frame from the labels' image-to-pitch mapping, and the
   3D skeleton is turned into pitch coordinates. Body facing is the direction perpendicular to the hip
   and shoulder lines, averaged.
6. **Body shape:** the angle between body facing and the line to the opponent's goal, read 0.32 s
   after the ball comes within reach. A flag marks players turning fast at that moment.
7. **Pressure:** distance to the nearest opponent, from SoccerNet's pitch positions.

## Limitations (read before use)

- **Broadcast only, labelled clips only.** v1 runs on SoccerNet Game State Reconstruction clips, which
  come with player boxes, tracks and pitch positions. It cannot take a raw video yet. Own-video mode
  is planned for v1.2 and will need a fixed camera.
- **Short clips, not whole matches.** Each match here is 14 to 21 clips of 30 s around events. Clubs
  have no names in the labels (A and B), and some players have no shirt number (shown as a track).
- **Receptions are not confirmed.** Reports use every candidate, and about 44% of candidates are not
  real receptions (check 4's precision).
- **The angle is an estimate.** On real broadcast it agreed with one coach within one of 8 arrows on
  78% of receptions (95% interval 70 to 85%), and the first rule failed that test at 67%. The 7.6
  degree error on synthetic players is a best case.
- **3D did not clearly beat 2D on real footage.** 3D was far better on synthetic players (check 2),
  ahead of 2D on check 3b but not significantly, and behind 2D on the action classifier (check 6).
- **Small players are noisy.** Players far from the camera are small and their pose is less reliable;
  frames without a camera fit are skipped. Camera errors turn into angle errors.
- **One reviewer.** Every human check was scored by one person, who is also the builder's client.
- **Speed was measured on labelled clips.** Check 5's 30 s per clip starts from SoccerNet's labels; own-video
  mode will add detection, tracking and calibration time.
- **Research use only.** The numbers are derived from SoccerNet, whose FAQ says research use only; no
  video frames are in this repo or its demo.

## Rebuild from scratch

The pipeline's data lives in `~/workspace/data/half-turn/`, outside git (`configs/base.yaml`). The 2D
pose runs on Kaggle (`notebooks/`); everything else runs on a laptop CPU. The commands, in order:

```bash
.venv/bin/python -m halfturn.coverage          # GSR coverage table from label files only
.venv/bin/python -m halfturn.db load           # test-split labels -> DuckDB
.venv/bin/python -m halfturn.receptions find   # reception candidates
.venv/bin/python -m halfturn.notebook_phase1   # Kaggle notebook: 2D pose in each candidate's window
.venv/bin/python -m halfturn.smooth load       # Kaggle pose results -> DuckDB, smoothed
.venv/bin/python -m halfturn.review serve      # check 4 review screen at http://127.0.0.1:8765
.venv/bin/python -m halfturn.review score      # check 4 -> results/check4.md
.venv/bin/python -m halfturn.orient cameras    # per-frame camera from the labels' homography
.venv/bin/python -m halfturn.orient lift       # both 3D lifters (pose env), facing, body shape -> DuckDB
.venv/bin/python -m halfturn.synthetic build   # render check 2's clips with Blender
.venv/bin/python -m halfturn.synthetic check   # consistency checks -> results/synthetic_set.md
.venv/bin/python -m halfturn.orient synthetic  # the same on the synthetic set (after halfturn.pose_frames)
.venv/bin/python -m halfturn.check2            # check 2 -> results/check2.md
.venv/bin/python -m halfturn.pack3             # blind review pack for checks 1 and 3
.venv/bin/python -m halfturn.review3 serve     # blind review screen at http://127.0.0.1:8766
.venv/bin/python -m halfturn.review3 score     # checks 1 and 3, scored once
.venv/bin/python -m halfturn.miss3             # check 3 miss analysis -> results/check3_misses.md, v11_dev.md
.venv/bin/python -m halfturn.v11 init|find|notebook|smooth|cameras|lift|recheck   # 0.32 s rule pipeline (own DuckDB)
.venv/bin/python -m halfturn.pack3b            # check 3b blind pack on the validation split
.venv/bin/python -m halfturn.review3b serve    # check 3b review screen at http://127.0.0.1:8767
.venv/bin/python -m halfturn.review3b score    # check 3b, scored once
.venv/bin/python -m halfturn.report halves     # each clip's half, from its label file (once)
.venv/bin/python -m halfturn.report build      # reports -> build/reports/
.venv/bin/python -m halfturn.check5 fetch|run  # check 5: one test clip, timed once on a GPU pose env (results/check5.md)
.venv/bin/python -m halfturn.site_evidence     # numbers for the portfolio story (no frames)
```

The action classifier (check 6):

```bash
.venv/bin/python -m halfturn.actions init      # own DuckDB; train-split labels over HTTP
.venv/bin/python -m halfturn.actions find      # pass/shot/challenge/run candidates
.venv/bin/python -m halfturn.pack_actions      # labelling pack; the finder's guess never reaches the page
.venv/bin/python -m halfturn.label_actions serve   # labelling screen at http://127.0.0.1:8768
.venv/bin/python -m halfturn.notebook_actions  # Kaggle notebook: 2D pose in the pack's windows
.venv/bin/python -m halfturn.actions lift      # keypoints smoothed, both lifters on CPU
.venv/bin/python -m halfturn.label_actions freeze --note "..."
.venv/bin/python -m halfturn.train_actions features|select|verify|test   # test runs once
```

The synthetic build needs Blender 5.3 and the Mixamo files listed in
`~/workspace/data/half-turn/synthetic/mixamo/MANIFEST.md`, which are not in this repo (Mixamo's terms
do not allow sharing them). Every random choice comes from the config's seed, so a rebuild gives the
same clips and angles.

## Layout

| Path | What |
|---|---|
| `halfturn/` | the package: labels and DuckDB, reception finder, pose, camera and facing, review screens, reports, app, demo |
| `blender/build_synthetic.py` | builds and renders one synthetic clip inside Blender |
| `configs/base.yaml` | paths (data outside git), defaults and every pre-registered rule |
| `notebooks/` | the Kaggle notebooks for the 2D pose runs |
| `docs/` | data and licence terms, the reading-rule change, the classifier plan, the Phase 6 plan |
| `results/` | every check's record, phase reports, `checks.md` (summary) and `final.md` (what it means) |
| `tests/` | `pytest` |

## Data and credit

- **SoccerNet Game State Reconstruction** (Somers et al., "SoccerNet Game State Reconstruction:
  End-to-End Athlete Tracking and Identification on a Minimap", CVPRW 2024). Hugging Face lists
  GPL-3.0; SoccerNet's FAQ says research use only, not commercial, and the footage belongs to the
  leagues. Half-Turn follows the stricter reading: research use, and no video frames in this repo or
  on any public page. Numbers, arrows and estimated skeletons derived from it keep this note.
- **Synthetic check set:** rendered in Blender with Mixamo characters and animations (Adobe). The raw
  files are not shared, and the renders are used for evaluation only, never to train a model.
- **Models:** RTMPose and VideoPose3D through MMPose (Apache 2.0); MotionBERT-Lite (code Apache 2.0).
  Weights are downloaded at run time, never committed. Details: [docs/data-terms.md](docs/data-terms.md).

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). The data it derives from SoccerNet keeps
SoccerNet's terms above.
