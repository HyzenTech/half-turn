# Phase 3: blind review pack for checks 1 and 3

Built 2026-12-18 by `python -m halfturn.pack3`, rules fixed in configs/base.yaml (review3) before
any marking. Uses Hafiz's STOP 2 choices: VideoPose3D is the main lifter, thresholds 60 / 120.
The pack (44 MB of broadcast crops and clips) is in ~/workspace/data/half-turn/review3/, outside
git, never published.

## Check 1: is the 2D pose usable?

100 player crops, one frame each from 100 different reception candidates' windows (seed 3), shuffled:
50 close shots (the player's box at least 126 px tall, the top quarter) and 50 wide. Each shows the
2D skeleton exactly as the tool uses it (smoothed, gaps filled). Hafiz marks usable or not. Pass
line: at least 80% usable in close shots; wide shots reported as they are.

## Check 3: would a coach agree?

195 items in random order: the 105 receptions Hafiz confirmed in check 4 that have an angle from every
method, plus 90 candidates from the 29 clips he did not review (he first says whether each is a
reception; about half should be). Per item: a 2-second clip around the player (1.5 s before the
first touch to 0.5 s after; the player ringed, white at the touch), the full frame at the touch, and
a minimap from the labels (players, ball, the goal he attacks, camera side at the bottom). He picks
the chest's facing from 8 arrows and open, half-turned or closed, or "can't tell". The page receives
no model output (a test checks pack.json). Pass line: 3D (VideoPose3D) within one arrow (45 degrees)
of his arrow on at least 75% of receptions, and better than 2D; reported with n, a 95% interval and
an exact McNemar test of 3D against 2D.

## Scoring

`python -m halfturn.review3 score` (server stopped) writes results/check1.md and results/check3.md
once, then freezes the marks: the server refuses changes and the scorer refuses to run again.
