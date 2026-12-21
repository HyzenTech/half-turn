# Check 5: is it fast enough to use?

**Result: PASS.** One 30-second clip (SNGS-121, 10 reception candidates) went from its label file and frames on disk to its report pages in **30 s** on the laptop's RTX 4050, against a pass line of under 180 s (3 minutes).

Pre-registered in configs/base.yaml check5 on 2026-12-21 before any timing: the clip rule (test-split clip with the median number of v1.1 candidates: sort by (candidates, name), take index 24 of 49), what is timed, one cold run (model loading counted, no warm-up) and the pass line. Hafiz chose the RTX 4050 at STOP 6a.

Hardware: NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, 617.71; CPU 13th Gen Intel(R) Core(TM) i7-13650HX; WSL2 (Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39); pose env torch and MMPose 2.1.2+cu121 1.3.2.

| stage | SNGS-121 (10 candidates) | SNGS-120 (18 candidates) |
|---|---:|---:|
| labels to positions | 0.2 s | 0.2 s |
| reception finder | 0.1 s | 0.1 s |
| 2D pose (GPU) | 20.8 s | 20.9 s |
| smoothing | 0.2 s | 0.3 s |
| cameras | 0.3 s | 0.4 s |
| lifting, facing, body shape (GPU) | 8.2 s | 9.2 s |
| report pages | 0.1 s | 0.1 s |
| **total** | **30.0 s** | **31.2 s** |

The second column is the test clip with the most candidates, timed right after as a worst case; it is described only and not part of the pass.

## Is it the same pipeline?

The laptop run used the real pipeline's functions in a scratch database. Against the v1.1 database (where the 2D pose ran on a Kaggle T4):

- SNGS-121: 10 candidates (the same as v1.1's 10); 593 2D poses on cuda:0; body shape (VideoPose3D) the same on 8 of 10, and the other 2 have no 3D angle in either run (note added after the run; numbers unchanged); facing differs by a median 0.02 degrees (largest 0.07).
- SNGS-120: 18 candidates (the same as v1.1's 18); 1146 2D poses on cuda:0; body shape (VideoPose3D) the same on 18 of 18; facing differs by a median 0.04 degrees (largest 0.75).

## Reading it

- The time is for a clip whose labels already give the players, ball and pitch positions (SoccerNet GSR). Own-video mode (v1.2) would add a detector, a tracker and a pitch calibration, which are not timed here.
- Fetching the clip is not counted. Model loading is: a second run in the same session would be faster.
- One run per clip, so the times carry run-to-run noise of a few seconds.
