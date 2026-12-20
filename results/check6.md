# Check 6: does 3D pose classify actions better than 2D? (step C4, run once)

**Result: FAIL.** On the 3 test-split matches (games 7, 8, 11; 88 windows from 39 clips), the main model (1D CNN, mean of seeds 0 1 2) scores macro-F1 **0.483 on 3D (VideoPose3D)** against **0.523 on 2D**: difference -0.041, paired 95% interval -0.149 to +0.060 (bootstrap over test clips, 2000 resamples, seed 7).

Pass line (configs/base.yaml check6, pre-registered before any label): 3D macro-F1 above 2D with the paired 95% interval of the difference above 0, and the better model at least 0.15 above the majority baseline.

- 3D above 2D: **no** (0.483 against 0.523)
- paired 95% interval of 3D minus 2D above 0: **no** (lower end -0.149)
- better model at least 0.15 above the majority baseline (0.117): **yes** (+0.406)

Test windows: pass 27, shot 9, challenge 29, run 23. Settings frozen at step C3 (results/check6_settings.json); the saved weights were loaded, nothing was retrained or re-chosen. Before this run the same weights were checked to give back the validation scores exactly.

## Reading it

- **3D did not beat 2D.** On the main model 3D is 0.04 lower, and the interval (-0.149 to +0.060) includes 0 on both
  sides, so the honest reading is "no detectable difference, if anything 2D ahead". The same held on validation
  (0.550 against 0.502), so the test agrees with what C3 showed.
- **3D is better at telling a run from a pass** (2 runs called passes, against 16 for 2D) **and worse at pass vs
  challenge** (33 passes called challenges, against 16): the lifted body seems to keep the running motion and lose
  the leg swing of a kick.
- **The simple baselines are close behind.** Logistic regression on mean and spread over time reaches 0.509 on 2D
  and 0.511 on MotionBERT; the 1D CNN adds little over it.
- **Speed from the labels** helps 3D more than 2D on test (3D + speed 0.537, the best number here; 2D + speed 0.526).
  Described only, as pre-registered; it is not part of the pass line.
- The models do learn the actions (0.52 against 0.117 for always guessing pass), so the floor is met; the failure is
  the comparison, not the classifier.

## Test macro-F1, every model (mean of the seeds; per-class F1 beside it)

| features | model | test macro-F1 | seeds | 95% interval | pass | shot | challenge | run |
|---|---|---:|---|---|---:|---:|---:|---:|
| 2D | cnn1d (main) | **0.523** | 0.518, 0.519, 0.533 | 0.412 to 0.637 | 0.53 | 0.30 | 0.54 | 0.72 |
| 2D | gru | **0.396** | 0.393, 0.367, 0.429 |  | 0.39 | 0.13 | 0.51 | 0.55 |
| 3D VideoPose3D (main) | cnn1d (main) | **0.483** | 0.477, 0.477, 0.494 | 0.374 to 0.597 | 0.43 | 0.22 | 0.52 | 0.75 |
| 3D VideoPose3D (main) | gru | **0.435** | 0.448, 0.409, 0.450 |  | 0.47 | 0.12 | 0.46 | 0.69 |
| 3D MotionBERT-Lite | cnn1d (main) | **0.435** | 0.445, 0.446, 0.414 |  | 0.45 | 0.27 | 0.38 | 0.64 |
| 3D MotionBERT-Lite | gru | **0.349** | 0.346, 0.355, 0.347 |  | 0.40 | 0.28 | 0.32 | 0.39 |
| 2D + speed | cnn1d (main) | **0.526** | 0.517, 0.509, 0.553 |  | 0.58 | 0.27 | 0.53 | 0.73 |
| 2D + speed | gru | **0.453** | 0.443, 0.469, 0.447 |  | 0.47 | 0.17 | 0.50 | 0.68 |
| 3D + speed | cnn1d (main) | **0.537** | 0.575, 0.499, 0.536 |  | 0.54 | 0.22 | 0.60 | 0.78 |
| 3D + speed | gru | **0.381** | 0.383, 0.383, 0.377 |  | 0.42 | 0.06 | 0.43 | 0.61 |
| 2D | logistic regression | 0.509 | | | 0.45 | 0.35 | 0.53 | 0.71 |
| 3D VideoPose3D (main) | logistic regression | 0.472 | | | 0.42 | 0.11 | 0.55 | 0.81 |
| 3D MotionBERT-Lite | logistic regression | 0.511 | | | 0.41 | 0.47 | 0.58 | 0.58 |
| 2D + speed | logistic regression | 0.505 | | | 0.46 | 0.25 | 0.53 | 0.78 |
| 3D + speed | logistic regression | 0.422 | | | 0.35 | 0.11 | 0.53 | 0.70 |
| (none) | majority class (pass) | 0.117 | | | 0.47 | 0.00 | 0.00 | 0.00 |

Described only, the same paired bootstrap: gru_3d minus gru_2d +0.039 (interval -0.048 to +0.130); cnn1d_mb minus cnn1d_2d -0.088 (interval -0.216 to +0.025).

## Confusion, main model (rows: Hafiz's label; columns: prediction; summed over the 3 seeds)

**2D**

| label | pass | shot | challenge | run |
|---|---:|---:|---:|---:|
| pass | 50 | 7 | 16 | 8 |
| shot | 7 | 8 | 10 | 2 |
| challenge | 32 | 8 | 43 | 4 |
| run | 16 | 3 | 3 | 47 |

**3D VideoPose3D (main)**

| label | pass | shot | challenge | run |
|---|---:|---:|---:|---:|
| pass | 34 | 7 | 33 | 7 |
| shot | 10 | 6 | 9 | 2 |
| challenge | 30 | 4 | 48 | 5 |
| run | 2 | 10 | 7 | 50 |

## Caveats

- 278 labelled windows in all (101 train, 89 validation, 88 test) from 9 matches; challenge ended at 77, 3 under the pre-registered 80 (results/action_labels.md), and shot has 28 (9 in test), so shot F1 moves a lot with one window.
- One labeller (Hafiz), no agreement check; the 44% "other" windows are left out of training and scoring.
- Pose comes from a single broadcast camera; 3D is lifted from the same 2D keypoints, so 3D can only add what the lifter's prior adds.

Command: `python -m halfturn.train_actions test` (refuses to run a second time).
