# Check 6, step C3: settings chosen on validation (test split not touched)

Trained on the 3 train-split matches (101 windows), settings chosen on the 3 validation matches (89 windows),
as pre-registered in configs/base.yaml check6. Labels: the frozen 530 (results/action_labels.md; challenge 77,
3 under the pre-registered 80, shot 28). The 88 test windows were not predicted; that is step C4, on Hafiz's go.
Settings are frozen in results/check6_settings.json.

| windows | pass | shot | challenge | run | all |
|---|---:|---:|---:|---:|---:|
| train | 32 | 8 | 31 | 30 | 101 |
| validation | 31 | 11 | 17 | 30 | 89 |

## Validation macro-F1 (mean of seeds 0, 1, 2) at the chosen setting

| features | model | width | dropout | lr | val macro-F1 | seeds | pass | shot | challenge | run |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 2D | cnn1d | 64 | 0.2 | 0.001 | **0.550** | 0.547, 0.561, 0.541 | 0.50 | 0.51 | 0.53 | 0.66 |
| 2D | gru | 64 | 0.2 | 0.001 | **0.475** | 0.453, 0.488, 0.485 | 0.50 | 0.45 | 0.35 | 0.60 |
| 3D VideoPose3D (main) | cnn1d | 32 | 0.2 | 0.001 | **0.502** | 0.488, 0.473, 0.543 | 0.53 | 0.30 | 0.45 | 0.73 |
| 3D VideoPose3D (main) | gru | 64 | 0.2 | 0.001 | **0.449** | 0.465, 0.424, 0.458 | 0.49 | 0.26 | 0.36 | 0.68 |
| 3D MotionBERT-Lite | cnn1d | 32 | 0.2 | 0.001 | **0.453** | 0.501, 0.446, 0.414 | 0.49 | 0.26 | 0.48 | 0.59 |
| 3D MotionBERT-Lite | gru | 64 | 0.2 | 0.001 | **0.360** | 0.346, 0.348, 0.387 | 0.43 | 0.22 | 0.26 | 0.53 |
| 2D + speed | cnn1d | 64 | 0.4 | 0.001 | **0.583** | 0.575, 0.617, 0.557 | 0.57 | 0.50 | 0.56 | 0.70 |
| 2D + speed | gru | 64 | 0.4 | 0.001 | **0.483** | 0.494, 0.479, 0.476 | 0.51 | 0.42 | 0.39 | 0.61 |
| 3D + speed | cnn1d | 64 | 0.2 | 0.001 | **0.527** | 0.546, 0.497, 0.537 | 0.56 | 0.33 | 0.47 | 0.74 |
| 3D + speed | gru | 64 | 0.2 | 0.001 | **0.436** | 0.444, 0.443, 0.419 | 0.53 | 0.20 | 0.31 | 0.70 |

Baselines on validation: majority class (pass) 0.129; logistic regression 2D 0.485, 3D VideoPose3D (main) 0.480, 3D MotionBERT-Lite 0.509, 2D + speed 0.474, 3D + speed 0.438.

## Reading it (validation only; not the check 6 result)

- **On validation, 2D is ahead of 3D**: 1D CNN 0.550 on 2D against 0.502 on VideoPose3D and 0.453 on MotionBERT. The GRU is below the CNN on every feature set. Check 6 is decided on the test split only.
- These numbers are optimistic: early stopping and the grid both used validation. The test run will be lower.
- All models are well above the majority baseline (0.129); logistic regression on summary features reaches 0.44 to 0.51, so the 1D CNN adds little on 3D (0.502 against 0.480) and is below it on MotionBERT (0.453 against 0.509); on 2D it adds 0.065.
- Shot (11 validation windows) and challenge (17) have the noisiest per-class F1. 3D does best on run and worst on shot.
- Adding speed from the labels helps both (2D + speed 0.583, 3D + speed 0.527); described only, as pre-registered.
- Retraining each chosen setting with the same seed gave the same validation score (CPU, deterministic).

## Done the same way at C4

Step C4 loads the saved weights (3 seeds per model) and predicts the 88 test windows once: macro-F1 per seed and
mean, per-class F1, confusion matrices, the paired clip bootstrap (2000 resamples, seed 7) for 3D minus 2D with the
1D CNN as the main model, and the pass line from configs/base.yaml check6.

Commands: `python -m halfturn.train_actions features`, then `python -m halfturn.train_actions select`.
