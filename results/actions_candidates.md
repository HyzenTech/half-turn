# Action classifier: candidate windows (step C1)

`python -m halfturn.actions find`, from the GSR labels only (rules in configs/base.yaml actions.finder). A candidate is a player and a moment; its window is 1.0 s before to 0.6 s after. **The finder's guess only decides which windows Hafiz is shown; his label is the class.** Nothing here has been checked by eye yet.

Clips: 164 (test 49, train 57, validation 58).

## By guess and split

| guess | train | validation | test | all |
|---|---:|---:|---:|---:|
| shot | 36 | 34 | 25 | 95 |
| challenge | 126 | 180 | 130 | 436 |
| pass | 250 | 242 | 232 | 724 |
| run | 848 | 755 | 692 | 2295 |

## By match

| split | game | clips | shot | challenge | pass | run |
|---|---:|---:|---:|---:|---:|---:|
| test | 7 | 16 | 9 | 65 | 76 | 218 |
| test | 8 | 19 | 9 | 36 | 87 | 245 |
| test | 11 | 14 | 7 | 29 | 69 | 229 |
| train | 4 | 18 | 8 | 47 | 81 | 288 |
| train | 6 | 19 | 14 | 43 | 76 | 268 |
| train | 9 | 20 | 14 | 36 | 93 | 292 |
| validation | 2 | 18 | 10 | 28 | 62 | 186 |
| validation | 3 | 21 | 13 | 85 | 90 | 324 |
| validation | 5 | 19 | 11 | 67 | 90 | 245 |

## Shots

Clips built around a shot (Shots on target, Shots off target, Goal, Penalty): 48. Shot guesses: 95, of which 84 in those clips, covering 47 of the 48; 11 in other clips. By rule: 40 because the ball's path heads at the goal, 55 because a pass guess falls in a shot clip's middle seconds (actions.shot_clip_seconds). Many of the second kind will not be shots; Hafiz's label decides.

| split | shot clips | with a shot guess | shot guesses |
|---|---:|---:|---:|
| train | 17 | 17 | 36 |
| validation | 18 | 17 | 34 |
| test | 13 | 13 | 25 |
