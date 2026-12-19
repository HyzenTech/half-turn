# Check 3: would a coach agree?

Blind review: for each reception Hafiz saw a 2-second clip around the player (first touch marked), the full frame at the touch and a minimap from the labels, then picked the player's facing from 8 arrows and open, half-turned or closed. No model output was shown. One reviewer, who is also the builder's client; scored once.

Items: 195 (105 confirmed in check 4, the rest candidates from unreviewed clips). Marked: 195. Not a reception: 63. Can't tell: 12. **Scored: 121 receptions.**

A method agrees when its angle is within 45 degrees of Hafiz's arrow ("within one arrow").

| method | within one arrow | 95% interval | mean difference | same body shape as Hafiz |
|---|---:|---:|---:|---:|
| 3D, VideoPose3D (main) | 81 of 121 (67%) | 58% to 75% | 38 deg | 51% |
| 3D, MotionBERT-Lite | 78 of 121 (64%) | 56% to 72% | 38 deg | 52% |
| 2D baseline | 69 of 121 (57%) | 48% to 65% | 47 deg | 52% |

3D (VideoPose3D) right where 2D is wrong: 24; 2D right where 3D is wrong: 12 (exact McNemar p = 0.065).

**Pass line: 3D within one arrow at least 75%, and beats 2D. Not passed.**
