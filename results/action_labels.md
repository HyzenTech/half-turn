# Action classifier: Hafiz's labels, first pass (step C2)

Hafiz labelled all 440 windows of the pack on 2026-12-20 (10:16 to 12:16, about 2 hours), blind to the
finder's guess. The labels stay in private/review/actions_labels.json (git-ignored). **Not frozen**: two
classes are under the pre-registered minimum (configs/base.yaml actions.pack: a class under 80 labelled windows
gets more windows of that guess, in the same order).

| label | train | validation | test | all | minimum 80 |
|---|---:|---:|---:|---:|---|
| pass | 30 | 29 | 27 | 86 | met |
| run | 29 | 29 | 23 | 81 | met |
| challenge | 18 | 11 | 22 | 51 | **under** |
| shot | 8 | 11 | 9 | 28 | **under** |
| other (not trained) | 65 | 71 | 58 | 194 | |
| all | 150 | 151 | 139 | 440 | |

How his labels sit against the finder's guesses (described only; the finder is not being tested):

| label \ guess | challenge | pass | run | shot |
|---|---:|---:|---:|---:|
| challenge | 41 | 3 | 0 | 7 |
| pass | 13 | 51 | 2 | 20 |
| run | 7 | 10 | 62 | 2 |
| shot | 2 | 2 | 1 | 23 |
| other | 52 | 49 | 50 | 43 |

- **Other is 44%** (194 of 440), about the same for every guess, so 246 windows are usable for the four classes.
- **Challenge (51):** 321 challenge guesses are not in the pack yet. About 36% of challenge guesses became
  challenges, so roughly 80 to 100 more windows would bring it to 80. They need his labels and a Kaggle pose run.
- **Shot (28):** every shot guess (95) is already in the pack, so the top-up rule cannot add any. Of the 95,
  23 became shots (path rule and clip-timing rule together), 20 passes and 43 other. The test split has 9 shots.

**Top-up (2026-12-20):** Hafiz chose "Top up, keep shot". 90 more challenge windows (A441 to A530) were added under
the rule; shot stays a class of its own at 28. See results/actions_pose.md.

## Final labels, frozen 2026-12-20

Hafiz labelled the 90 top-up windows; all 530 have a label. **Frozen** on his word ("ok i follow you" to the
proposal "Freeze at 77") with `python -m halfturn.label_actions freeze`: private/review/actions_labels_frozen.json,
sha256 `06b57313341c…`. Training reads only the frozen file.

| label | train | validation | test | all | minimum 80 |
|---|---:|---:|---:|---:|---|
| pass | 32 | 31 | 27 | 90 | met |
| run | 30 | 30 | 23 | 83 | met |
| challenge | 31 | 17 | 29 | 77 | **3 under, after one top-up** |
| shot | 8 | 11 | 9 | 28 | **under; cannot be topped up** |
| other (not trained) | 79 | 92 | 81 | 252 | |
| all | 180 | 181 | 169 | 530 | |

- **Departure from the pre-registered rule, stated here for the write-up:** the rule asks for more windows until a
  class reaches 80. Challenge got one top-up (90 windows, 26 became challenges, 29%) and ended at 77; Hafiz chose to
  freeze rather than add a second top-up. Shot could not be topped up and stays its own class at 28.
- Usable for the four classes: 278 windows (train 101, validation 89, test 88). Validation has 17 challenges and
  11 shots, test 29 and 9, so per-class F1 for those two will be noisy.
