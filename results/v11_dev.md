# v1.1 development: when to read the body (check 3 as the development set)

Hafiz decided on 2026-12-19 that check 3's marks may be used to choose v1.1's reading moment, and that check 3 stays a FAIL (results/check3.md). Everything here is tuned on those 121 receptions, so the numbers are optimistic; check 3b, on the validation split and marked blind, is the test.

## How far the ball is from the feet

Image distance from the ball's centre to the bottom middle of the player's box, in box heights, median over the 121 receptions, by frames after the in-reach frame (the frame v1.0 reads):

| frames after | 0 | 2 | 4 | 6 | 8 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| distance | 0.60 | 0.46 | 0.38 | 0.37 | 0.38 | 0.41 | 0.45 | 0.44 |

The ball reaches the feet about 4 to 6 frames after the in-reach frame.

## Reading moments compared

The angle is the circular mean over orient.touch_frames around the reading frame, as in v1.0. The saved poses end 12 frames after the in-reach frame, so a later reading is taken at the window's last frame (column "capped"); the longer window in step 3.1b removes that limit.

| reading moment | VideoPose3D | MotionBERT-Lite | 2D | median frames after | capped |
|---|---:|---:|---:|---:|---:|
| fixed delay, 0 frames (0.00 s) | 81 of 121 (67%, 58-75%) | 78 | 69 | 0 | 0 |
| fixed delay, 2 frames (0.08 s) | 81 of 121 (67%, 58-75%) | 75 | 69 | 2 | 0 |
| fixed delay, 4 frames (0.16 s) | 81 of 121 (67%, 58-75%) | 77 | 70 | 4 | 0 |
| fixed delay, 6 frames (0.24 s) | 84 of 121 (69%, 61-77%) | 80 | 73 | 6 | 0 |
| fixed delay, 8 frames (0.32 s) | 90 of 121 (74%, 66-81%) | 86 | 70 | 8 | 0 |
| fixed delay, 10 frames (0.40 s) | 90 of 121 (74%, 66-81%) | 82 | 70 | 10 | 0 |
| ball nearest the feet: first low point | 78 of 121 (64%, 56-72%) | 76 | 64 | 6 | 14 |
| ball first within 0.3 box heights of the feet | 84 of 121 (69%, 61-77%) | 83 | 68 | 6 | 9 |
| ball nearest the feet: lowest point in 1 s | 84 of 121 (69%, 61-77%) | 80 | 67 | 10 | 44 |

**Proposed rule: read the body 8 frames (0.32 s) after the in-reach frame** (configs/base.yaml contact.delay_s). It is the earliest of the best fixed delays (8 and 10 tie). The ball-based rules do worse: the ball's box in the labels is too rough to find the touch frame. Reading 8 frames on is about 2 to 4 frames after the ball reaches the feet, as the player takes the touch.

Caveats: the delay is the best of nine rules on the same 121 receptions, so expect less on fresh ones; VideoPose3D sees a padded future near the window's end, which the longer window will change; one reviewer.

## The turning flag

Turning = the VideoPose3D facing moved more than the threshold over the 4 frames up to the reading frame.

| threshold | flagged | flagged within one arrow | not flagged within one arrow |
|---|---:|---:|---:|
| over 15 deg | 26 (21%) | 18 of 26 (69%, 50-83%) | 72 of 95 (76%, 66-83%) |
| over 20 deg | 13 (11%) | 8 of 13 (62%, 36-82%) | 82 of 108 (76%, 67-83%) |
| over 30 deg | 6 (5%) | 3 of 6 (50%, 19-81%) | 87 of 115 (76%, 67-83%) |

**Proposed: over 20 degrees in 4 frames.** The flag is weak once the body is read later: it marks few receptions and their intervals overlap the rest. It can only say "less certain" in the reports; it is not used for any pass line.
