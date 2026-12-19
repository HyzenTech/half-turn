# Check 3: where VideoPose3D missed

Diagnosis of check 3 after it was scored (`python -m halfturn.miss3`). **Check 3 stays a FAIL**: VideoPose3D within one arrow on 81 of 121 receptions against a 75% line set before the review (results/check3.md). Nothing here re-scores it. Shares in brackets are 95% intervals where given; most groups are small.

Misses: 40. MotionBERT-Lite is wrong on 36 of them and 2D on 28.

## How far off

| VideoPose3D off by | misses |
|---|---:|
| 45-90 deg | 34 |
| 90-135 deg | 5 |
| over 135 deg (wrong way round) | 1 |

20 misses are within 67.5 degrees (one and a half arrows). The tool is rarely the wrong way round; it is usually about one arrow off.

## What the misses have in common

- **They lean toward the incoming ball.** In 33 of 40 misses VideoPose3D faces the player more toward where the ball came from than Hafiz did (median 33 degrees from the ball's direction against his 95).
- **So it calls them more closed.** In 33 of 40 misses the tool's facing is further from the goal line than his. Of the half-turned misses, the tool says closed on 12 and open on 8.
- **They are players still turning.** Over the 8 frames after the tool's moment the VideoPose3D angle moves a median 23 degrees for misses and 9 for hits.
- **The moment is early.** The tool reads the body at the reception's first frame, the first frame the ball is within reach (1.5 m, or inside the widened box). Hafiz marked his arrows "when the player got a first touch of a ball" (2026-12-19), the real contact. results/v11_dev.md measures how much later that is.

## What does not explain them

**Shot (player box at least 126 px = close)**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| close | 27 | 19 (70%) | 15 (56%) |
| wide | 94 | 62 (66%) | 54 (57%) |

**Player box height**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| under 80 px | 25 | 18 (72%) | 12 (48%) |
| 80-100 | 37 | 24 (65%) | 22 (59%) |
| 100-126 | 34 | 22 (65%) | 22 (65%) |
| 126-160 | 19 | 13 (68%) | 11 (58%) |
| over 160 | 6 | 4 (67%) | 2 (33%) |

**Hafiz's facing relative to the camera**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| facing the camera | 22 | 14 (64%) | 16 (73%) |
| side-on | 76 | 52 (68%) | 39 (51%) |
| back to the camera | 23 | 15 (65%) | 14 (61%) |

**VideoPose3D vs MotionBERT-Lite disagreement (cannot flag misses)**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| under 15 deg | 103 | 68 (66%) | 59 (57%) |
| 15-30 | 14 | 11 (79%) | 9 (64%) |
| over 30 | 4 | 2 (50%) | 1 (25%) |

Clips and players: the 40 misses come from 38 players in 25 of 37 clips; 2 players miss twice. No clip has more than 3 misses. Confirmed in check 4: 62 of 94 (66%, 56-75%); new candidates: 19 of 27 (70%, 52-84%).

## Smaller patterns (few receptions each)

**Hafiz's arrow (pitch frame, deg counter-clockwise from the right-hand goal)**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| 0 deg | 31 | 22 (71%) | 17 (55%) |
| 45 deg | 8 | 4 (50%) | 2 (25%) |
| 90 deg | 11 | 5 (45%) | 5 (45%) |
| 135 deg | 16 | 14 (88%) | 13 (81%) |
| 180 deg | 23 | 13 (57%) | 10 (43%) |
| -135 deg | 11 | 6 (55%) | 7 (64%) |
| -90 deg | 10 | 8 (80%) | 8 (80%) |
| -45 deg | 11 | 9 (82%) | 7 (64%) |

**Player speed over the half second before**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| under 1 m/s | 12 | 5 (42%) | 8 (67%) |
| 1-3 | 48 | 30 (62%) | 27 (56%) |
| 3-5 | 28 | 18 (64%) | 14 (50%) |
| over 5 | 33 | 28 (85%) | 20 (61%) |

**Hafiz's body shape**

| | receptions | VideoPose3D within one arrow | 2D within one arrow |
|---|---:|---:|---:|
| open | 64 | 48 (75%) | 36 (56%) |
| half | 43 | 22 (51%) | 24 (56%) |
| closed | 14 | 11 (79%) | 9 (64%) |

Hafiz's shape marks agree with the shape his own arrow gives against the line to the goal centre (60/120) on 77% of receptions, so no angle could match his shape marks every time. Check 3b works the shape out from his arrow (decided 2026-12-19).

One reviewer, who is also the builder's client. Analysis written after scoring; it guides v1.1 and proves nothing.
