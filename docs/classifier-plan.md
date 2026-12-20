# Half-Turn action classifier plan: does 3D pose tell actions apart better than 2D?

Status: written 2026-12-19 after Hafiz said "README, then classifier" (scope "Both", decided 2026-12-18).
**Decisions taken 2026-12-19: "Go with defaults"** (all six as drafted below; shot stays its own class).
Step C1 built the same day (finder, counts, labelling pack and page). C2 Kaggle run approved 2026-12-20 ("Yeah if
thats better", run while he labels): pose and lifting done (results/actions_pose.md), check 6 pre-registered
(configs/base.yaml check6) before any label exists; C2 ends when his labels are in. First pass: challenge 51 and shot 28 under 80; he chose "Top up, keep shot" (90 more challenge windows, a second pose run; shot stays at 28). After the top-up challenge reached 77; he chose to freeze at 77 (3 under the rule). Labels frozen 2026-12-20; C3 started on the same word. **C3 done 2026-12-20** (results/actions_c3.md; settings frozen in results/check6_settings.json): on validation the 2D CNN (0.550) is ahead of 3D (0.502). C4 run 2026-12-20 on his "Run C4 test": **check 6 FAIL** (3D 0.483, 2D 0.523, interval -0.149 to +0.060; results/check6.md). STOP C4; Phase 4 (the report) next. Every later step waits for
his go at the STOP before it, and each Kaggle run is asked for separately.

## Where it comes from

The eight-project plan (Project 4, minimum version): "about 400 player clips you label in 4 classes
(pass, shot, challenge, run); a GRU or 1D CNN trained on 2D poses and on 3D poses; split by match clip,
never by frame". Its measure: "action macro-F1 on clips from matches never seen in training, for 2D
against 3D features, over 3 seeds", and "use root-relative 3D pose only; take pitch position from the
GSR minimap data instead". The Half-Turn plan Doc lists it as a stretch goal; Hafiz chose "Both".

The question it answers is the research one: **do 3D pose features classify short football actions
better than 2D ones, on matches the model never saw?** It is a comparison, not a product feature; the
report (Phase 4) does not depend on it.

## What we have

- **SoccerNet GSR: 164 labelled 30 s clips from 9 matches**, 3 per split, disjoint: train (games 4, 6, 9;
  57 clips), validation (2, 3, 5; 58), test (7, 8, 11; 49). The train split has not been used yet.
- Each clip is built around one SoccerNet event (`action_class` in gsr/clips.csv). That tells us where
  shots are, since shots are rare:

  | clip's event | train | validation | test |
  |---|---:|---:|---:|
  | shot on or off target, goal, penalty | 17 | 18 | 13 |
  | foul (likely a challenge nearby) | 5 | 6 | 5 |
  | clearance, corner, free kick, kick-off, offside, card, substitution | 35 | 34 | 31 |

  So **about 50 shots at most** in the whole set (some shot clips will show the shot from too far or
  off camera; a few clips may hold two). Passes, runs and challenges are common in every clip.
- Player boxes, tracks, team, and pitch positions for players and ball from the labels; the reception
  finder; 2D pose (RTMPose) and both lifters already working; the camera from the labels' homography.
- 2D pose exists only in reception windows on the test and validation splits. **The classifier needs a
  new Kaggle pose run** on action windows in all three splits.

## Classes (defaults for Hafiz to change at STOP C0)

| class | definition for labelling (draft) |
|---|---|
| pass | the player kicks the ball to a teammate, any distance, ground or air; includes crosses and clearances that are aimed |
| shot | the player kicks or heads the ball at goal |
| challenge | the player contests the ball with an opponent within touching distance: tackle, block, shoulder duel, aerial duel |
| run | the player moves fast (about 4 m/s or more) for most of the window without touching the ball |
| other (not trained) | none of the above, more than one of them, or can't tell; kept and counted, left out of training and scoring |

A window is **1.6 s** (40 frames, 1.0 s before the moment and 0.6 s after), one player, ringed in the clip.

## How it works

1. **Candidates from the labels, not from pose** (laptop, labels read from the zips without extracting):
   - pass and shot: the ball leaves a player's reach and speeds up (the reception finder run the other
     way); shot if the ball heads at the goal mouth, and every candidate in a shot clip's middle seconds;
   - challenge: two opponents within 1.5 m of each other and of the ball;
   - run: a player over 4 m/s for 1 s with no ball within 3 m.

   Candidates only decide what Hafiz is shown. **His label is the class**, and the heuristic's guess is
   never on the page.
2. **Labelling pack and page**, as checks 3 and 3b: a close clip and a wide clip of the ringed player, a
   minimap, keys for the 5 classes. Shown in random order with classes mixed. Target **about 400 labelled
   windows**: every shot found (about 50), and pass, challenge and run drawn to about 110 to 120 each,
   spread across all 9 matches. Roughly 1.5 to 2 hours of his time. Labels are saved to private/ and frozen
   when he says he is done.
3. **2D pose on Kaggle** in each labelled window plus 0.5 s either side (for smoothing), then the same
   smoothing and both lifters on the laptop CPU.
4. **Features, two versions, same windows and model:**
   - 2D: the 17 image keypoints, root-relative (pelvis), scaled by box height, plus confidence;
   - 3D: VideoPose3D's root-relative 17 joints (as the plan says). MotionBERT-Lite as a second 3D run,
     reported, not the main one.

   Pitch position, ball and speed are **left out of both**, so the comparison is pose against pose.
   A third run adds the player's speed from the labels, described only.
5. **Models:** a small 1D CNN (main) and a GRU, trained from scratch (no pretrained weights on SoccerNet).
   Baselines: majority class, and logistic regression on summary features. Class-weighted loss for
   the small shot class.
6. **Split by match, never by frame or clip:** train on train-split matches, choose settings on
   validation matches, **test once on the test split's 3 matches**. Settings are frozen before the test run.

## Check 6: does 3D pose classify actions better than 2D? (pre-registered at STOP C2, before training)

- Measure: macro-F1 over the 4 classes on the test split, mean of 3 seeds, for 2D and for 3D; per-class
  F1 and the confusion matrix beside it.
- Uncertainty: bootstrap over test clips (paired, the same resamples for 2D and 3D) for the difference
  in macro-F1.
- **Proposed pass line: 3D macro-F1 above 2D, with the paired 95% interval of the difference above 0.**
  Plus a floor so the comparison means something: the better model's macro-F1 at least 0.15 above the
  majority-class baseline. If 3D does not beat 2D, that is the finding, and the write-up says so (as the
  Half-Turn plan does for body shape).
- Expected weakness, written down now: the shot class has at most about 13 test examples (13 test clips are built around a shot), so its F1
  will be noisy; the macro-F1 interval will be wide.

## Steps and STOPs

| step | what | runs where | ends with |
|---|---|---|---|
| C0 | This plan | | **STOP C0**: Hafiz decides the items below |
| C1 | Candidate finder for the 4 classes on all 3 splits from the labels (train split labels read for the first time); counts per class and match; the labelling pack and page (no heuristic guess shown, tested); pre-register sampling rule and seed in configs/base.yaml actions | laptop | **STOP C1**: counts (are there enough shots?), page ready; ask for the Kaggle run |
| C2 | Hafiz labels (about 400). In parallel, with his OK: Kaggle 2D pose on the windows of every built item; lift on CPU. Pre-register check 6 (model, features, seeds, metric, pass line) in configs/base.yaml before any training | Hafiz; Kaggle; laptop | **STOP C2**: label counts, his "other" rate, run report |
| C3 | Train and choose settings on train and validation only; freeze | laptop GPU (RTX 4050) or CPU | **STOP C3**: validation numbers, frozen settings |
| C4 | Run once on the test split: results/check6.md; README and results updated | laptop | **STOP C4**: result, then Phase 4 (the report) |

Optional, if Hafiz wants an agreement number: at C2 he relabels 50 windows blind a few days later,
and the agreement with his first pass is reported (it caps how well any model can do).

## What stays the same

Body-shape checks 1 to 4 and 3b are not touched. No frames or video in git; clips and packs stay in
~/workspace/data/half-turn/; nothing pushed; local commits only. The synthetic Mixamo set is never used
for training (Mixamo terms). Trained weights come from SoccerNet-derived data, so they stay private
unless Hafiz decides otherwise after checking the terms.

## Time

About 3 working days of build plus Hafiz's 1.5 to 2 hours of labelling, as the "Both" decision said. It
pushes Phase 4 (the report) back by that much. STOP 4 was planned around Dec 29 and STOP 6 around Jan 2;
with v1.1 and the classifier first, Jan 3 is unlikely for Phase 6.

## Decisions for Hafiz at STOP C0

1. **Classes and definitions:** the four above as drafted, or changes (for example: clearances count as
   passes? headers? a carry with the ball counts as run?).
2. **Shots:** keep shot as its own class with about 50 examples (noisy F1), or merge shot into "strike"
   (pass or shot) and add another class.
3. **Size:** about 400 windows (about 50 shots, about 115 each of the rest), or another number.
4. **Order:** classifier before Phase 4 as you said, knowing it moves the report and the release past Jan 3.
5. **Pass line for check 6** as proposed (3D above 2D with the paired interval above 0, and the floor over
   the majority baseline), or another.
6. **Kaggle run** in C2: asked again at STOP C1, not approved by this plan.
