# Data, model and licence terms

Checked 2026-12-18. Pages read on that date are listed under Sources. This is a reading of the
terms for a non-commercial portfolio project, not legal advice.

## Summary

| Source | Terms found | How Half-Turn uses it |
|---|---|---|
| SoccerNet GSR (SN-GSR-2025) | Hugging Face card: GPL-3.0, not gated. SoccerNet FAQ: research only, no commercial use; the broadcast footage is the leagues' copyright | Research only. No frames or video in git or on any public page. Numbers, skeletons and pitch arrows may be published with credit |
| KTH Multiview Football II | "May only be used for academic research", "may not be used for commercial purposes", cite Kazemi et al., BMVC 2013 | Check 2 only (angle error). Images never published; only error numbers, with the citation. **Hafiz to confirm the "academic research" reading (below)** |
| RTMPose (MMPose 1.3.2) | Apache 2.0 (code and released weights) | 2D pose |
| MotionBERT-Lite | Code Apache 2.0. The author's Hugging Face copy of the weights carries the same Apache 2.0 LICENSE file, but the model card names no licence | 3D pose. Weights downloaded at run time, never committed or redistributed |
| Human3.6M (training data of both lifters) | Research use only | Another reason to keep lifter weights out of the repo and the tool non-commercial |

## SoccerNet Game State Reconstruction

- **Where**: [SoccerNet/SN-GSR-2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) on Hugging Face.
  The API reports `license: gpl-3.0`, `gated: false`, last modified 2024-10-22.
- **Files**: train.zip 9.76 GB, valid.zip 11.17 GB, test.zip 8.85 GB, challenge.zip 5.31 GB
  (35.1 GB in all). Labels are version 1.3.
- **Clips**: 57 train, 58 validation, 49 test, and 36 challenge clips with no public labels; 30 s
  each at 25 fps, 1920x1080. The [task page](https://www.soccer-net.org/tasks/game-state-reconstruction)
  still says 57/59/50, from the 2024 release. The plan's "200 clips" counts the challenge set.
- **Access**: the [data page](https://www.soccer-net.org/data) says public datasets download
  directly, and only datasets with protected video are gated behind the SoccerNet NDA. GSR is not gated.
- **Use** ([FAQ](https://www.soccer-net.org/faq)):
  - "The SoccerNet dataset is meant for research purposes, it is not intended for commercial purposes."
  - The videos' copyright "belongs to each European leagues".
  - Training models is allowed ("please cite our work").
  - Screenshots and clips are allowed "in research papers/presentations" when the source is credited.
- **Conflict**: the GPL-3.0 tag on Hugging Face and the FAQ's research-only rule disagree. Half-Turn
  follows the stricter one: research and non-commercial only.
- **Half-Turn's rule is stricter than the FAQ**: no frames on the public site or in the repo. The 2D
  smoke drawing crops a frame, so it stays in the private Kaggle output.
- **Shipped derived data** (Phase 6) will carry a note that it comes from SoccerNet GSR, with the
  GPL-3.0 tag and the research-only FAQ.
- **Cite**: Somers et al., "SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and
  Identification on a Minimap", CVPRW 2024 ([arXiv 2404.11335](https://arxiv.org/abs/2404.11335)).

## KTH Multiview Football Dataset II

- **Where**: the URL in the brief (csc.kth.se/~vahidk/football_data.html) returns 404. The dataset
  page is <https://www.csc.kth.se/cvap/cvg/?page=footballdataset2>.
- **Terms, verbatim**: "The dataset may only be used for academic research. The dataset may not be
  used for commercial purposes. If you use the dataset please cite the paper: Multi-view Body Part
  Recognition with Random Forests. V. Kazemi, M. Burenius, H. Azizpour, J. Sullivan. In Proceedings
  of BMVC 2013."
- **Reading**: Half-Turn is non-commercial research, published as a portfolio project. "Academic" is
  narrower than "non-commercial". It was downloaded on the plan's instruction ("if KTH allows use");
  Hafiz confirms at STOP 0 that the use fits. If not, delete
  `~/workspace/data/half-turn/kth/` and check 2 falls back to lifter agreement only.
- **Downloaded**: the 3D part only, to `~/workspace/data/half-turn/kth/zips/` (outside git), with
  sha256 in `SHA256SUMS` there:
  - player1sequence1.zip (220 MB), player1sequence2.zip (215 MB), player2sequence1.zip (253 MB),
    player2sequence2.zip (263 MB);
  - code3d.zip (8 KB, the authors' MATLAB reader and format notes).
  - The 2D-only FOOTBALL5907.zip (236 MB) is not needed and was skipped.
- **Use**: check 2 only (true body angle from the 3D hips and shoulders against the tool's angle from
  one view). Publish only error numbers, with the citation. No KTH image is published.

## Models

- **RTMPose-m** (body8, 256x192, COCO 17 keypoints) from MMPose 1.3.2
  ([repo](https://github.com/open-mmlab/mmpose), Apache 2.0). Checkpoint
  `rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth`, sha256 `e48f03d0…75f2`.
- **MotionBERT-Lite**, 3D pose fine-tuned on Human3.6M, "global" variant
  ([code](https://github.com/Walter0807/MotionBERT), Apache 2.0, commit `705d3a9`). Weights
  `FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin` from the author's Hugging Face copy
  ([walterzhu/MotionBERT](https://huggingface.co/walterzhu/MotionBERT)), which replaces the
  OneDrive links in the README. sha256 `98111553…148f`.
- **VideoPose3D** (Phase 2, second lifter) through MMPose's reimplementation (Apache 2.0). The original
  facebookresearch repo is CC BY-NC 4.0; its weights are not used.

## Sources

Read 2026-12-18:

- [SN-GSR-2025 on Hugging Face](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (card and file API)
- [SoccerNet data page](https://www.soccer-net.org/data)
- [SoccerNet FAQ](https://www.soccer-net.org/faq)
- [SoccerNet GSR task page](https://www.soccer-net.org/tasks/game-state-reconstruction)
- [sn-gamestate README](https://github.com/SoccerNet/sn-gamestate)
- [KTH Multiview Football Dataset II](https://www.csc.kth.se/cvap/cvg/?page=footballdataset2)
- [MotionBERT README](https://github.com/Walter0807/MotionBERT) and
  [weights on Hugging Face](https://huggingface.co/walterzhu/MotionBERT)
- [MMPose RTMPose body8 model index](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/body8/rtmpose_body8-coco.yml)
