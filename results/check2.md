# Check 2: is the angle right where the truth is known?

The synthetic Blender set (results/synthetic_set.md): 20 clips of 60 frames, 4 Mixamo players each, a broadcast-like camera high and to the side. The tool ran on the rendered frames as it does on SoccerNet: RTMPose-m on each labelled box (laptop CPU), the same smoothing, both lifters, and the camera rebuilt from the labels' ground points. Its facing angle is compared with the true facing from each character's rig (perpendicular to the hip and shoulder lines, averaged).

**Synthetic players are easier than real ones**: clean renders with no motion blur, compression, crowding or real kits, exact labels, and a camera that the labels pin down exactly (its rebuilt rotation matches the true one to 0.000 degrees here; on SoccerNet it jitters by 0.2 degrees frame to frame, up to a few degrees on bad frames). This error is a best case.

Usable player-frames: 4628 of 4777; 4559 have an angle from every method (69 lack a rebuilt camera: frames where too few players stand on the pitch to fit it). 95% intervals resample whole clips.

| method | mean abs. error | 95% interval | median | within 45 deg | over 90 deg off |
|---|---:|---:|---:|---:|---:|
| 3D, MotionBERT-Lite | **7.9** | 7.2 to 8.7 | 6.7 | 100% | 0.0% |
| 3D, VideoPose3D | **7.6** | 6.8 to 8.4 | 6.2 | 100% | 0.0% |
| 2D baseline (shoulder line) | **22.1** | 18.4 to 26.4 | 13.7 | 86% | 3.5% |
| 2D, hips and shoulders | **25.5** | 22.3 to 29.3 | 20.3 | 85% | 1.5% |

**Pass line: 3D error under 30 degrees and lower than 2D. Pass** for both lifters (7.9 and 7.6 degrees against 22.1 for the 2D baseline).

## Where the error comes from

By how the player stands to the camera (true facing against the direction to the camera):

| view | player-frames | MotionBERT | VideoPose3D | 2D baseline |
|---|---:|---:|---:|---:|
| facing the camera | 1162 | 7.4 | 6.4 | 17.1 |
| side-on | 2242 | 6.9 | 7.8 | 30.0 |
| back to the camera | 1155 | 10.3 | 8.3 | 11.8 |

The 2D shoulder line is weakest when the player faces toward or away from the camera: the shoulders then lie almost along the camera's line of sight, so a small error in the image is a large error on the pitch. That is the case the 3D step is for.

By box height:

| box height | player-frames | MotionBERT | VideoPose3D | 2D baseline |
|---|---:|---:|---:|---:|
| under 100 px | 1204 | 7.8 | 6.7 | 28.7 |
| 100 to 140 px | 1957 | 8.0 | 7.9 | 22.6 |
| 140 px and up | 1398 | 7.9 | 7.8 | 15.7 |

By animation:

| animation | player-frames | MotionBERT | VideoPose3D | 2D baseline |
|---|---:|---:|---:|---:|
| jog_forward | 570 | 6.2 | 4.6 | 21.3 |
| jog_strafe_left | 562 | 8.1 | 7.4 | 17.0 |
| offensive_idle | 568 | 8.3 | 9.3 | 21.5 |
| receive | 533 | 10.0 | 11.8 | 17.5 |
| receive_soccerball | 593 | 8.1 | 6.2 | 29.6 |
| running | 583 | 8.4 | 6.3 | 11.2 |
| soccer_pass | 574 | 7.9 | 8.4 | 31.3 |
| soccer_spin | 576 | 6.5 | 6.8 | 26.9 |

With the true camera instead of the rebuilt one (same frames): 3D, MotionBERT-Lite 7.9, 3D, VideoPose3D 7.6, 2D baseline (shoulder line) 22.1, 2D, hips and shoulders 25.5. The rebuilt camera costs nothing here because the synthetic labels are exact.

The two lifters agree with each other within 7.4 degrees on average on these frames.
