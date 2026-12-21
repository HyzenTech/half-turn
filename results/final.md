# Half-Turn v1: what the checks found

Written 2026-12-21 at Phase 6. The record of each check is in [checks.md](checks.md) and the files it
links; this page says what they mean together. Nothing here was re-scored: checks 3 and 6 stay FAILs.

## The question

Can broadcast video tell you whether a player receives on the half-turn, and does lifting the pose
to 3D tell you more than the flat image does?

## Short answer

- **Yes, roughly.** With the body read 0.32 s after the ball comes within reach, the tool's 3D facing
  agreed with a coach within one of 8 arrows on 94 of 120 receptions from matches it had never seen
  (78%, 95% interval 70 to 85%; pass line 75%). Its first rule, which read the body earlier, failed the
  same kind of test at 67%.
- **3D helps where the truth is clean, and is not clearly better on real broadcast.** On synthetic
  players with a known true facing, 3D was off by 7.6 degrees against 22.1 for 2D. On real receptions
  it was ahead of 2D by 6 (94 against 88 of 120), which is not significant (McNemar p = 0.42). On the
  side question, telling pass, shot, challenge and run apart, 2D was slightly ahead (macro-F1 0.523
  against 0.483).

## The checks

| # | Question | Result | Verdict |
|---|---|---|---|
| 1 | Is the 2D pose usable? | 96% of close-shot crops usable (48 of 50), wide 84% | PASS |
| 2 | Is the angle right where the truth is known? | synthetic Blender set: 3D 7.6 degrees, 2D 22.1 | PASS (best case) |
| 3 | Would a coach agree? (first rule) | 3D within one arrow on 81 of 121 (67%), 2D 57% | **FAIL** |
| 3b | Would a coach agree? (0.32 s rule, unseen matches) | 3D 94 of 120 (78%), 2D 88 (73%), p = 0.42 | PASS, narrowly |
| 4 | Does it find the receptions? | recall 112 of 112; precision 56% | PASS |
| 5 | Is it fast enough? | 30 s per 30 s clip on a laptop RTX 4050 (busiest clip 31 s); line 180 s | PASS |
| 6 | Does 3D tell actions apart better than 2D? | 3D 0.483, 2D 0.523; difference -0.041 (-0.149 to +0.060) | **FAIL** |

## What the reports show (all 12 match/club reports)

1,001 receptions with a 3D angle, in 107 clips from 6 matches (562 validation, 439 test). These are
the finder's candidates, not confirmed receptions.

- **Shares:** open 40%, half-turned 36%, closed 24% by 3D; 2D gives almost the same shares (39%, 36%,
  25%). The two agree on the shape of a single reception 62% of the time; when they differ it is
  almost always by one step (open against half, or half against closed). They call opposite shapes on
  40 receptions (4%).
- **Pitch zone:** closed receptions are least common in the defensive third (20%) and most common in
  the attacking third (27%).
- **Pressure:** with an opponent under 3 m, 20% of receptions were closed, against 26% with more than
  6 m. Close pressure is rare in these clips (118 of 1,001), so this is a small sample.
- **Turning:** 16% of receptions are flagged as turning fast at the moment the body is read; on check
  3b the tool agreed with the coach on only 4 of 10 of those.

## Why check 3 failed, and what changed

The first rule read the body at the first frame the ball was within reach, about 2 m before the touch,
when players were still turning toward the ball. 34 of the 40 misses were 45 to 90 degrees off, not
back to front. Reading 8 frames (0.32 s) later fixed most of them on check 3's own receptions, but
that was found on the scored set, so the rule was frozen and tested once on new receptions from three
other matches: check 3b. Details: [check3_misses.md](check3_misses.md), [../docs/v1.1-plan.md](../docs/v1.1-plan.md).

## Caveats that hold for every number

- One reviewer, who is also the builder's client, scored checks 1, 3, 3b and 4 and labelled check 6.
- Check 2's players are synthetic and easier than real ones (no motion blur, compression, crowds or
  real kits), so 7.6 degrees is a best case.
- MotionBERT-Lite did better than VideoPose3D on check 3b (104 of 120); VideoPose3D stays the main
  lifter because it was chosen at STOP 2, before that result.
- Check 6's challenge class ended at 77 labelled windows, 3 under its pre-registered 80, and shot at 28.
- SoccerNet clips are 30 s around events, not whole matches, and clubs have no names.
