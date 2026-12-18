# Phase 1: reception finder, 2D pose in windows, smoothing, review screen

Run 2026-12-18 on the SoccerNet GSR **test split** (49 clips of 30 s from 3 matches). Numbers only:
no frames here (the drawings and review videos show broadcast frames and stay outside git).

## Labels in DuckDB

`python -m halfturn.db load` reads the test split's labels over HTTP (no frames downloaded) into
`~/workspace/data/half-turn/halfturn.duckdb` (outside git): table `clips` (164 clips, all splits) and
table `positions` (563,234 rows: every labelled box with its pitch position, team, jersey, role).

## Reception finder

`python -m halfturn.receptions find`, from the labels alone. A candidate is a player's first touch
(the ball within 1.5 m of his feet on the pitch, or inside his widened box low down) on a ball that
arrives fast (3 m/s or more) after being free, or that comes from another player. A player's own
dribble touches are left out. Built to find too many: the analyst rejects false ones.

| kind | candidates | meaning |
|---|---:|---|
| pass_or_loose | 235 | ball free for 0.3 s or more and fast, then at his feet |
| handover | 213 | ball goes straight from another player to him |
| first_touch_seen | 32 | he has the ball in the clip's first frames (the start is not seen) |
| own_ball_back | 14 | same player, but the ball was away 1 s or more and came back fast |
| **all** | **494** | median 10 per 30 s clip |

Review clips for check 4 (seeded, spread over the three matches): SNGS-116, 117, 118, 123, 125, 126,
129, 133, 134, 135, 138, 139, 140, 149, 187, 191, 193, 196, 198, 200 (216 candidates).

## 2D pose in each candidate's window (Kaggle)

Private notebook `hyzentech/half-turn-phase-1` (T4), built by `python -m halfturn.notebook_phase1`:
RTMPose-m on the candidate player's labelled box from 1.5 s before the first touch to 0.5 s after
(38 + 12 frames at 25 fps). Run time 15.7 min in all, of which pose 9.4 min.

- 23,955 poses (0.024 s each), for all 494 candidates. 945 window frames had no box for the player
  (he was off screen or unlabelled) and were skipped.
- Candidate player's box: median 104 px tall, 10% under 75 px.
- RTMPose keypoint score: median 0.65; 95.8% of points at 0.3 or more; hips and shoulders (the
  joints the facing angle uses) 97.5%.

## Smoothing

`python -m halfturn.smooth load` → table `pose2d` (raw and smoothed x, y per joint and frame).
Each joint's track is fitted with a local quadratic over ±4 frames, weighted by keypoint score
(points under 0.3 get no weight). Where too little confident data is nearby the point stays empty:
4.6% of smoothed points.

Jitter of hips and shoulders (frame-to-frame second difference, as a share of box height):

| | median | 90th percentile |
|---|---:|---:|
| raw | 1.62% | 4.77% |
| smoothed | 0.77% | 1.74% |

## Review screen (check 4)

`python -m halfturn.review serve` (local only, 127.0.0.1): plays each review clip (960x540 video made
on Kaggle, outside git) with the label boxes drawn over it. Hafiz answers yes / no / unsure per
candidate, clicks a player to add a missed reception, and ticks "Clip done". Marks are saved to
`private/review/` (git-ignored). `python -m halfturn.review score` writes `results/check4.md`:
recall = confirmed candidates / (confirmed + added), only on clips marked done, with a 95% Wilson
interval; pass line 80%.

**Check 4: pass.** Recall 100% (112 of 112; 95% interval 97% to 100%) on 20 clips, precision 56%. Details in results/check4.md.

## Ten example receptions

`python -m halfturn.examples` draws 10 receptions (10 clips, largest boxes first): 4 frames each
(1 s and 0.5 s before, the touch, 0.4 s after), raw keypoints as dots, the smoothed skeleton in
colour, the ball's box. Saved to `~/workspace/data/half-turn/phase1_examples/` (private: broadcast
frames). In every strip the skeleton sits on the player through the turn; one strip has
only three frames because the player had no box 1 s before.
