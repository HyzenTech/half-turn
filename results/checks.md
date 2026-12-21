# Half-Turn checks: summary

Each check's pass line was written before it ran, and each blind review was scored once; the files
linked below are the record and are not edited afterwards. One reviewer (Hafiz), who is also the
builder's client. Updated 2026-12-21, after check 5.

| # | question | data | result | pass line | verdict | record |
|---|---|---|---|---|---|---|
| 1 | Is the 2D pose usable? | 100 shuffled crops, test split | close 48/50 usable (96%, 95% interval 87-99%); wide 42/50 (84%) | at least 80% usable in close shots | PASS | [check1.md](check1.md) |
| 2 | Is the angle right where the truth is known? | synthetic Blender set, 20 clips, 4559 player-frames | mean abs. error: VideoPose3D 7.6 deg, MotionBERT-Lite 7.9, 2D 22.1 | 3D under 30 deg and lower than 2D | PASS | [check2.md](check2.md) |
| 3 | Would a coach agree? (v1.0) | 121 receptions, test split | VideoPose3D 81/121 (67%, 58-75%); MotionBERT-Lite 78; 2D 69 (57%); McNemar p = 0.065 | VideoPose3D within one arrow on at least 75%, and more than 2D | **FAIL** | [check3.md](check3.md) |
| 3b | Would a coach agree? (v1.1) | 120 receptions, validation split (3 matches not seen before) | VideoPose3D 94/120 (78%, 70-85%); MotionBERT-Lite 104 (87%); 2D 88 (73%); McNemar p = 0.418 | the same as check 3 | PASS | [check3b.md](check3b.md) |
| 4 | Does it find the receptions? | 20 clips reviewed end to end | recall 112/112 (100%, 97-100%); precision 56% | recall at least 80% | PASS | [check4.md](check4.md) |
| 6 | Does 3D pose tell actions apart better than 2D? | 88 labelled windows, test split (games 7, 8, 11), 3 seeds | macro-F1 1D CNN: 3D (VideoPose3D) 0.483, 2D 0.523; 3D minus 2D -0.041, paired 95% interval -0.149 to +0.060; majority 0.117 | 3D above 2D, paired interval above 0, best model 0.15 over majority | **FAIL** | [check6.md](check6.md) |
| 5 | Is it fast enough to use? | one 30 s test clip (SNGS-121, median by candidates) on the laptop RTX 4050, timed once | 30.0 s from labels and frames on disk to report pages; busiest test clip 31.2 s (described only) | under 3 min | PASS | [check5.md](check5.md) |

## How to read checks 3 and 3b

- **Check 3 stays a FAIL.** v1.0 read the body at the first frame the ball came within reach, about
  2 m before the touch; most misses were players still turning toward the ball
  ([check3_misses.md](check3_misses.md)).
- **v1.1 reads the body 0.32 s (8 frames) later.** That delay was chosen on check 3's own receptions
  ([v11_dev.md](v11_dev.md), [v11_recheck.md](v11_recheck.md)), so it was frozen and tested on fresh
  receptions from other matches: check 3b. Hafiz's own touch frames there came a median of 4 frames
  after the in-reach frame (middle half 1 to 8).
- **Check 3b passes the line, with two caveats.** 3D beat 2D on count (22 receptions where only 3D was
  right, 16 where only 2D was), but that difference is not significant (p = 0.418). The 95% interval
  for VideoPose3D (70-85%) reaches below the 75% line.
- **MotionBERT-Lite did better than VideoPose3D on check 3b** (87% against 78%). VideoPose3D stays the
  main lifter (chosen at STOP 2, when the two tied on check 2); this is reported, not acted on.
- **The turning flag** marks receptions where the angle moves more than 20 degrees in 4 frames: on
  check 3b, 4 of 10 flagged receptions agreed with Hafiz, against 90 of 110 unflagged.

The "how sure" line in reports quotes both check 3 and check 3b.
