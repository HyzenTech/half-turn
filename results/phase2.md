# Phase 2: 3D, pitch orientation, body shape, check 2

Run 2026-12-18, all on the laptop's CPU (no Kaggle run in this phase). Details:
results/check2.md (synthetic set) and results/phase2_soccernet.md (SoccerNet test split).

## What was built

- **Camera from the labels** (`halfturn/camera.py`, `python -m halfturn.orient cameras`). GSR has no
  camera matrices, so each frame's camera is rebuilt from the homography of the boxes' ground points:
  focal length from two constraints (smoothed over the clip), then rotation and position. On the
  synthetic set it matches the true camera exactly. On the 49 SoccerNet test clips (32,049 frames)
  the rebuilt camera is plausible: always on the near side, about 50 m from the centre spot, x near 0,
  9 to 18 m up, tilted about 11 degrees down, focal about 3,550 px. Its rotation changes by 0.18
  degrees from one frame to the next (median), 2.4 degrees at the 95th percentile.
- **Both lifters** (`halfturn/lift.py`): MotionBERT-Lite and VideoPose3D (MMPose, 243 frames,
  trained on detected 2D). Input upsampled from 25 to 50 fps, as they were trained. CPU pose env and
  checkpoints in ~/workspace/data/half-turn/models/ (outside git; checkpoint hashes checked).
  494 windows lifted in 4.7 minutes (0.57 s a window).
- **Pitch orientation** (`halfturn/orient.py`): each 3D skeleton is turned from the virtual camera
  aimed at the player into the real camera, then into the pitch frame; facing = perpendicular to the
  hip and shoulder lines, averaged. The reception's angle is the mean over the touch and the two frames
  before.
- **2D baseline**: the shoulders' pixels projected onto a horizontal plane at 1.4 m, facing =
  perpendicular to that line.
- **Body shape**: angle to the line from the player to the opponent's goal; open under 60,
  half-turned 60 to 120, closed over 120 (defaults). DuckDB tables: cameras, facing (per frame),
  receptions_shape (per candidate), synthetic_facing.

## Check 2 (synthetic set): pass

| method | mean abs. error | 95% interval (by clip) |
|---|---:|---:|
| 3D, MotionBERT-Lite | 7.9 deg | 7.2 to 8.7 |
| 3D, VideoPose3D | 7.6 deg | 6.8 to 8.4 |
| 2D baseline (shoulder line) | 22.1 deg | 18.4 to 26.4 |

Pass line: 3D under 30 degrees and lower than 2D. Both lifters pass by a wide margin. 2D is worst
side-on to the camera (30 degrees), where the shoulder line runs along the line of sight. A best case:
clean renders and exact labels (results/check2.md says why).

## SoccerNet (no truth: agreement only)

On 105 of the 112 receptions Hafiz confirmed: MotionBERT and VideoPose3D differ by 10.7 degrees on
average and give the same body shape 90% of the time; 3D and 2D differ by 30 to 33 degrees and give
the same shape only 61 to 66% of the time. MotionBERT's angle is the steadiest over a window (1.7
degrees a frame, VideoPose3D 2.0, 2D 4.1). With the default thresholds the confirmed receptions are
44% open, 35% half-turned, 21% closed (MotionBERT; VideoPose3D within 1 point).

## Ten drawings

`python -m halfturn.drawings3d`: 10 confirmed receptions (one per clip, seeded): the broadcast crop
with the 2D pose, both 3D skeletons in the pitch frame seen from the camera's side, and a top view of
the pitch with each method's arrow and the line to goal. In ~/workspace/data/half-turn/phase2_drawings/
(private: broadcast frames). The two lifters agree within 20 degrees on all 10 (within 7 on 7 of
them). 3D and 2D are within 25 degrees on 7; on the other 3 they differ by 36 to 60 degrees and the
body-shape label changes (SNGS-117, SNGS-198, SNGS-200). In SNGS-198 another player overlaps the box
and the 2D pose takes a stray limb, which the 3D inherits too. Which method is right on the
disagreements is for check 3 (blind review), not for these drawings.

## Hafiz's choices at STOP 2 (2026-12-18)

"Send VideoPose3D, 60/120": **VideoPose3D is the main lifter** (MotionBERT-Lite stays as the second, for
comparison) and the **thresholds stay at 60 / 120** (open under 60, closed over 120). Recorded in
configs/base.yaml (orient.main_lifter, body_shape).

## What was put to Hafiz at STOP 2

1. **Main lifter.** Tied on check 2 (intervals overlap). MotionBERT is steadier on SoccerNet;
   VideoPose3D's weights come with MMPose under Apache 2.0, while MotionBERT's weights page names no
   licence (research use only, never redistributed; the demo ships no weights either way).
   Either is defensible; the other stays as the second lifter, as in the plan.
2. **Angle thresholds.** Default 60 / 120. Shares under 45/135 and 75/105 are in
   results/phase2_soccernet.md. The confirmed receptions' angle to goal has quartiles 37, 63 and 107
   degrees.

Limits found: crowded touches (overlapping boxes) spoil the 2D pose and so the 3D; 51 of 494
candidates have no angle at the touch (no rebuilt camera or no box); the camera's position is less
certain than its rotation (only the rotation matters for the angle).
