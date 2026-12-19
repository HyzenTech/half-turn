# Check 3b: would a coach agree? (v1.1, validation split)

Blind review on 58 clips from 3 matches Hafiz had not reviewed. For each item he saw a close and a wide clip of the player (ringed in one colour throughout; the clip's start and end jittered, so the tool's moment was not shown) and a minimap, said whether it was a reception, stepped to the frame of the first touch and picked the chest's facing from 8 arrows, or can't tell. Body shape comes from his arrow and the goal line. Rules fixed in configs/base.yaml review3b before marking; one reviewer, who is also the builder's client; scored once.

Items walked in pack order: 313 (of 400 built). Not a reception: 193. Can't tell: 0. **Scored: 120 receptions** (pre-registered: the first 120).

v1.1 reads the body 0.32 s after the in-reach frame. A method agrees when its angle is within 45 degrees of Hafiz's arrow ("within one arrow").

| method | within one arrow | 95% interval | mean difference | same body shape as Hafiz's arrow |
|---|---:|---:|---:|---:|
| 3D, VideoPose3D (main) | 94 of 120 (78%) | 70% to 85% | 30 deg | 72% |
| 3D, MotionBERT-Lite | 104 of 120 (87%) | 79% to 92% | 23 deg | 80% |
| 2D baseline | 88 of 120 (73%) | 65% to 80% | 37 deg | 67% |

3D (VideoPose3D) right where 2D is wrong: 22; 2D right where 3D is wrong: 16 (exact McNemar p = 0.418).

Turning flag: 10 flagged, within one arrow 4 of 10; not flagged 90 of 110 (described, not part of the pass).

Hafiz's touch frame minus the in-reach frame: median 4 frames (middle half 1 to 8); v1.1 reads at +8 (described, not part of the pass).

**Pass line (pre-registered): VideoPose3D within one arrow on at least 75% of scored receptions, and more than 2D. PASS.**

Check 3 (v1.0, test split) stays a FAIL at 67%: results/check3.md.
