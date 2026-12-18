# Phase 2 on SoccerNet

Cameras rebuilt for 32049 frames of the 49 test clips with candidates. A reception's angle is the circular mean over the first touch and the two frames before it.

Of the 112 receptions Hafiz confirmed in check 4, 105 have an angle from every method (the others have no rebuilt camera or no box at the touch). No truth here: these numbers say how far the methods agree, not which is right. Check 3 (Phase 3) is the blind test against Hafiz's eye.

| pair | confirmed receptions: mean difference | within 45 deg | all candidates: mean difference |
|---|---:|---:|---:|
| MotionBERT vs VideoPose3D | 10.7 | 96% | 11.4 |
| MotionBERT vs 2D baseline | 33.1 | 80% | 32.0 |
| VideoPose3D vs 2D baseline | 30.3 | 79% | 32.1 |

Frame-to-frame change of the angle inside the windows (median; a body turns smoothly, so lower is steadier): MotionBERT 1.7, VideoPose3D 2.0, 2D baseline 4.1 degrees.

### Body shape of the confirmed receptions under different thresholds

Angle between facing and the line to the opponent's goal. Default: open under 60, closed over 120. Hafiz picks the thresholds at STOP 2.

| thresholds | method | open | half-turned | closed |
|---|---|---:|---:|---:|
| 45 / 135 | 3D, MotionBERT-Lite | 30% | 54% | 16% |
| 45 / 135 | 3D, VideoPose3D | 31% | 52% | 16% |
| 45 / 135 | 2D baseline (shoulder line) | 30% | 52% | 18% |
| 60 / 120 | 3D, MotionBERT-Lite | 44% | 35% | 21% |
| 60 / 120 | 3D, VideoPose3D | 44% | 34% | 22% |
| 60 / 120 | 2D baseline (shoulder line) | 46% | 35% | 19% |
| 75 / 105 | 3D, MotionBERT-Lite | 61% | 12% | 27% |
| 75 / 105 | 3D, VideoPose3D | 58% | 18% | 24% |
| 75 / 105 | 2D baseline (shoulder line) | 55% | 23% | 22% |

Same label (default thresholds) per reception: MotionBERT and VideoPose3D 90%, MotionBERT and 2D 61%, VideoPose3D and 2D 66%. The shares above look alike across methods, but 3D and 2D often put the same reception in different classes.

MotionBERT angle to goal on the confirmed receptions: quartiles 37, 63, 107 degrees.
Shares agree between methods only as far as the angles do; with n = 105 a share has a 95% interval of about +-10 points.
