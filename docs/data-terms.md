# Data, model and licence terms

Checked 2026-12-18. Pages read on that date are listed under Sources. This is a reading of the
terms for a non-commercial portfolio project, not legal advice.

## Summary

| Source | Terms found | How Half-Turn uses it |
|---|---|---|
| SoccerNet GSR (SN-GSR-2025) | Hugging Face card: GPL-3.0, not gated. SoccerNet FAQ: research only, no commercial use; the broadcast footage is the leagues' copyright | Research only. No frames or video in git or on any public page. Numbers, skeletons and pitch arrows may be published with credit |
| KTH Multiview Football II | "May only be used for academic research", "may not be used for commercial purposes" | **Dropped 2026-12-18.** Not used; data and code deleted |
| Mixamo (Adobe) characters and animations | Free with an Adobe ID. Royalty-free in personal, commercial and non-profit projects, films and games. No distribution of the raw character or animation files. Not for training machine-learning models | Check 2's synthetic set: rendered clips and their true angles. FBX files stay outside git and are never shared. **Evaluation only: never used to train or fine-tune a model** |
| Blender | Free software under the GPL | Renders the synthetic set (Phase 2) |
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
  smoke drawing crops a frame, so it stays in the private Kaggle output. Phase 1's review videos (20 clips,
  960x540) and example drawings stay outside git in ~/workspace/data/half-turn/, are served only on
  127.0.0.1 by the review screen, and are never published.
- **Shipped derived data** (Phase 6) will carry a note that it comes from SoccerNet GSR, with the
  GPL-3.0 tag and the research-only FAQ.
- **Cite**: Somers et al., "SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and
  Identification on a Minimap", CVPRW 2024 ([arXiv 2404.11335](https://arxiv.org/abs/2404.11335)).

## KTH Multiview Football Dataset II: dropped

- **Decision**: Hafiz dropped it on 2026-12-18, because its terms allow academic research only, and
  Half-Turn is a portfolio project, not academic research.
- **Terms, verbatim** ([dataset page](https://www.csc.kth.se/cvap/cvg/?page=footballdataset2)):
  "The dataset may only be used for academic research. The dataset may not be used for commercial
  purposes."
- **What was removed**: it had been downloaded on 2026-12-18 (3D part, 906 MB, outside git) for
  check 2. The same day, these were deleted:
  - the data in `~/workspace/data/half-turn/kth/`;
  - the reader `halfturn/kth.py`, its test, and `results/kth_check.md`.
- **What stays**: no KTH data or image was ever committed. The deleted reader code remains in the local
  commit 113a41d, which was never pushed.
- **Replacement**: check 2 now uses a synthetic Blender set with Mixamo characters (see Mixamo below).

## Mixamo (Adobe): characters and animations for the synthetic set

- **Access**: the [Mixamo FAQ](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html) (last
  updated Sep 14, 2021) says Mixamo "is available free for anyone with an Adobe ID", and needs no
  Creative Cloud subscription.
- **Use**: the same FAQ says "You can use both characters and animations royalty free for personal,
  commercial, and non-profit projects", including films and video games. Renders of Mixamo
  characters in Half-Turn's write-up and demo fall under this.
- **Redistribution**: the licensing FAQ pinned in Adobe's Mixamo community forum,
  ["Mixamo FAQ - Licensing, Royalties, Ownership, EULA and TOS"](https://community.adobe.com/questions-696/mixamo-faq-licensing-royalties-ownership-eula-and-tos-589400),
  says "really the only thing you can't do is distribute the raw character and animation files".
  It also rules out "Any type of free distribution of character or animation raw files".
  So the FBX files live in `~/workspace/data/half-turn/synthetic/mixamo/`, outside git, and are
  never committed, uploaded or shared. That includes Kaggle datasets and the public demo.
- **Machine learning**: the same post says "The only research application Mixamo content can't be
  used in is training machine-learning models". The synthetic set is therefore for evaluation only
  (check 2). It is never used to train, fine-tune or select a model's weights. Choosing between the
  two lifters and the angle thresholds at STOP 2 uses checks 2 and 3 as the plan describes, with no
  training.
- **Credit**: not required ("are not required to give credit"). The write-up credits Mixamo anyway.
- **Caveat**: that forum post is a community FAQ (posted by "TylerG 3D"), not a legal document. Adobe's
  [General Terms of Use](https://www.adobe.com/legal/terms.html) govern; the page did not render for
  a text read on 2026-12-18, so no Mixamo-specific clause there was checked.
- **Rendered**: 2026-12-18, 20 short clips for check 2 (`python -m halfturn.synthetic build`), kept in
  `~/workspace/data/half-turn/synthetic/clips/`, outside git. Only summary numbers
  (`results/synthetic_set.md`) are in the repo.
- **Downloaded**: 2026-12-18, with Hafiz's Adobe account. 5 characters and 8 animations; the list,
  settings and sha256 are in `~/workspace/data/half-turn/synthetic/mixamo/MANIFEST.md`.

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
- [Mixamo FAQ](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html) and
  [the pinned Mixamo licensing FAQ in Adobe's community forum](https://community.adobe.com/questions-696/mixamo-faq-licensing-royalties-ownership-eula-and-tos-589400)
- [MMPose RTMPose body8 model index](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/body8/rtmpose_body8-coco.yml)
