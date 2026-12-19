# v1.1 re-check on check 3's receptions (development set)

`python -m halfturn.v11 recheck`. The frozen v1.1 pipeline (2D pose 1.5 s before to 1.0 s after the in-reach frame, body read 0.32 s after it) on the receptions Hafiz scored in check 3. **This is not a check and does not change check 3, which stays a FAIL at 67% (results/check3.md).** The reading moment was chosen on these same receptions, so it is optimistic; check 3b on the validation split is the test.

| pipeline | VideoPose3D within one arrow | MotionBERT-Lite | 2D | VideoPose3D right, 2D wrong / the reverse | McNemar p |
|---|---:|---:|---:|---:|---:|
| v1.0 (as scored) | 81 of 121 (67%, 58-75%) | 78 | 69 | 24 / 12 | 0.065 |
| v1.1 | 91 of 121 (75%, 67-82%) | 91 | 70 | 29 / 8 | 0.001 |

2 of the 121 have no v1.1 angle (no camera calibration at the new reading frame) and count as misses above; the rule was not changed for them.

Turning flag (20 deg over 4 frames): 14 of 121 flagged; within one arrow 8 of 14 flagged and 83 of 107 not flagged.

## The run

2D pose on Kaggle (private notebook hyzentech/half-turn-v11, GPU T4): 29.4 min in all, 11.3 MB of keypoints pulled back (no frames). Window 38 frames before to 25 after the in-reach frame; test 30233 poses (22 ms each); validation 36131 poses (22 ms each). Smoothing and both lifters ran on the laptop CPU.

| split | candidates | with a 3D angle | turning |
|---|---:|---:|---:|
| test | 494 | 439 | 77 |
| validation | 581 | 562 | 84 |

One reviewer, who is also the builder's client.
