# Action classifier: 2D pose and 3D lifting in the labelling windows (step C2)

Kaggle: private notebook hyzentech/half-turn-actions, version 1, GPU T4, run 2026-12-20 with Hafiz's OK
("Yeah if thats better", relayed from his other session). 18.3 min in all; 5.0 MB of keypoints pulled back
(no frames) to ~/workspace/data/half-turn/kaggle/actions/. Built by `python -m halfturn.notebook_actions`
from the pack's key: ids, clips, frames and track ids only, never a guess or a label.

RTMPose-m ran 37 frames before each window's moment to 27 after (the 41-frame window, 1.0 s before to 0.6 s
after, plus 12 frames each side for smoothing):

| split | windows | poses | frames with no box for the player | ms per pose |
|---|---:|---:|---:|---:|
| train | 150 | 9624 | 85 | 31 |
| validation | 151 | 9727 | 78 | 32 |
| test | 139 | 8879 | 115 | 31 |

On the laptop (`python -m halfturn.actions lift`): smoothing as in Phase 1 (mean keypoint score 0.59; 6.4% of
smoothed points left empty and filled before lifting), then VideoPose3D and MotionBERT-Lite on the CPU in
274 s. All 440 windows lifted (28,230 frames), root-relative, no missing values. 432 windows have all 41
window frames; the other 8 miss some (the fewest is 28) where the player has no box.

Output: ~/workspace/data/half-turn/lift/actions_pose3d.npz (candidate_id, frame, prepared 2D keypoints, both
lifters' 3D joints) and table pose2d in halfturn_actions.duckdb. Nothing here has seen Hafiz's labels.

Check 6 (the test) is pre-registered in configs/base.yaml check6, before any label exists.

## Challenge top-up (2026-12-20)

Hafiz's first labels left challenge at 51 and shot at 28, under the pre-registered 80 (results/action_labels.md).
He chose "Top up, keep shot": `python -m halfturn.pack_actions --more challenge 90` added the next 90 challenge
guesses in the same round-robin order (A441 to A530, 10 per match, 30 per split; the first 440 items and their
order unchanged). Shot cannot be topped up (every shot guess was already in the pack) and stays its own class.

Kaggle: private notebook hyzentech/half-turn-actions-topup, version 1, T4, 6.4 min, only the 90 new windows
(`python -m halfturn.notebook_actions --run actions_topup --skip-done actions`): 5,831 poses, no frame without
a box, 1.1 MB of keypoints. `python -m halfturn.actions lift` then lifted all 530 windows (34,061 frames, 345 s);
the 440 earlier windows came out identical to the first lift.
