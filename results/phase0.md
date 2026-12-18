# Phase 0: setup and data

2026-12-18. Local commits only; nothing pushed or published.

## What is ready

- **Repo**: `half-turn/`, Opposition Scout's layout. Package `halfturn/`, `configs/base.yaml`,
  `tests/` (pytest), `docs/`, `notebooks/`, `results/`. `private/` holds the handoff and is
  git-ignored. Data lives in `~/workspace/data/half-turn/`, outside git.
- **Terms**: [docs/data-terms.md](../docs/data-terms.md).
- **KTH Multiview Football II**: downloaded and checked on 2026-12-18, then dropped the same day
  (Hafiz: its terms allow academic research only). Data and code deleted; check 2 now uses a
  synthetic Blender set (Phase 2).
- **Coverage table**: [coverage.md](coverage.md), from the GSR label files only. No frames were
  downloaded to the laptop.
- **Kaggle notebook**: [notebooks/phase0_kaggle.ipynb](../notebooks/phase0_kaggle.ipynb). Built by
  `python -m halfturn.notebook` from the repo's own modules. Its pose code was dry-run on the
  laptop's CPU against the real test zip, read over HTTP (results below).

## Findings that change the plan

1. **GSR has no camera matrices.** Labels v1.3 give, per frame, pitch-line points and each person's
   pitch position (`bbox_pitch_raw`). There is no camera model. The calibration can be rebuilt,
   though: a homography from people's box bottoms to their pitch positions fits with a median error
   under 0.27 m in every clip (8 mm in a typical one). Its implied focal length is about 2,900 to
   3,700 px (clip medians by split), which is plausible for broadcast. Phase 2 rebuilds the camera
   rotation from that homography; the plan's "per-frame calibration" means this.
   - The focal length cannot be recovered when the camera has no pan. That is a degenerate case of the
     maths, found by a unit test. Use a per-clip focal estimate for frames looking straight down the
     pitch.
2. **Only 9 matches.** The 164 labelled clips come from 3 matches per split, and no match spans two
   splits. Splitting by match holds by construction. But every share in the reports comes from a
   handful of matches, and the reports should say so.
3. **Calibration gaps are zoomed-in shots.** "Calibration usable" counts frames with at least 6 people
   on the ground. The test split's gap (92.5% flagged, 87.2% usable) is frames with fewer people, not
   bad fits: in the worst clip, no frame fits worse than 0.5 m. A 4-point minimum would recover some
   (78 of 261 frames in that clip). The minimum is in `configs/base.yaml`.
4. **Players are small.** The median player box is about 100 px tall at 1080p; 24% are under 80 px.
   This is why check 1 reports close and wide shots apart.
5. **3D lifting jitters without smoothing.** In the dry run, limb lengths varied by up to 35% over a
   2-second window. The 2D pose was good (mean keypoint score 0.67), and the 3D facing matched the
   frame (chest toward the camera). Phase 1 smooths the 2D; Phase 2 may need a bone-length
   constraint.
6. **The checkpoint is "global".** MotionBERT-Lite's `global` checkpoint does not centre on the
   pelvis. Its output must have the pelvis subtracted, not just zeroed, or the hips detach from the
   body. The dry run caught this; the fix is in `halfturn/smoke.py`.

## Laptop dry run of the smoke test (CPU)

Clip SNGS-116 (test split), player track 16, 50 frames (2 s), median box 206 px.

| Measure | Value |
|---|---|
| RTMPose-m, CPU | 0.91 s a frame |
| MotionBERT-Lite, CPU, 50 frames with flip averaging | 0.18 s |
| Mean 2D keypoint score | 0.67 |
| 3D chest direction (z, -1 = toward camera) | -0.91 |
| Largest limb-length variation over the window | 35% |

Check 5 (under 3 minutes for a 30-second clip on the RTX 4050) is measured in Phase 1.

## Kaggle run (GPU)

Private notebook `hyzentech/half-turn-phase-0`, version 1, run 2026-12-18 with GPU T4 and Internet on.
Claude pushed it with the Kaggle CLI on Hafiz's instruction. The whole notebook took 2.6 minutes.
Outputs (0.38 MB) are in `~/workspace/data/half-turn/kaggle/phase0/`, outside git; the 2D drawing
crops a broadcast frame and stays private.

| Measure | Value |
|---|---|
| Machine | 2 x Tesla T4 (15 GB each), 4 CPUs, 32 GB RAM |
| Disk | `/kaggle/working` 21 GB (saved with the version); `/tmp` 2.7 TB free (not saved) |
| Image | Python 3.13, torch 2.11 (cu130); the pinned pose environment (Python 3.10, torch 2.1.2 cu121, mmcv 2.1.0, MMPose 1.3.2) installs and sees the GPU |
| GSR `test.zip` download | 8.85 GB in 28 s, size matches the listing |
| Test-split coverage | 49 clips, 3 matches, calibration usable 87.2%, ball box 92.0%, median player box 111 px: the same as the laptop's table |
| Smoke test | Same player and window as the laptop. RTMPose-m 0.041 s a frame (22 times the CPU speed); MotionBERT-Lite 0.06 s for the window; mean keypoint score 0.67, chest direction -0.91 and limb-length variation 35%, all matching the CPU run |
| Weekly GPU quota | Not recorded: the CLI run cannot see it; Kaggle shows it under Settings |

The GPU results match the CPU dry run, so the pinned pose stack gives the same answer on both.
Kaggle has retired the P100, so "GPU" now means the T4.
