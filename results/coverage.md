# Coverage: SoccerNet GSR (SN-GSR-2025, labels v1.3)

Built 2026-12-18 by `python -m halfturn.coverage` from the label files only;
no frames were downloaded. Frames are 1920x1080 at 25 fps, 750 per clip.

| split      |   clips |   games |   frames |   camera flag % |   calibration usable % |   ball box % |   player boxes |   box height p50 (px) |   lowest clip p10 (px) |   boxes under 80 px % |
|:-----------|--------:|--------:|---------:|----------------:|-----------------------:|-------------:|---------------:|----------------------:|-----------------------:|----------------------:|
| train      |      57 |       3 |    42750 |            97.4 |                   97   |         94.1 |         629078 |                   101 |                     46 |                  23.7 |
| validation |      58 |       3 |    43500 |            94.9 |                   93.5 |         93   |         645520 |                    94 |                     45 |                  29.5 |
| test       |      49 |       3 |    36750 |            92.5 |                   87.2 |         92   |         484148 |                   111 |                     53 |                  15.8 |
| all        |     164 |       9 |   123000 |            95   |                   92.9 |         93.1 |        1758746 |                   102 |                     45 |                  23.6 |

- **camera flag %**: frames the labels mark `has_labeled_camera`.
- **calibration usable %**: frames where a homography fitted to at least 6 people's ground points (box bottom-middle to `bbox_pitch_raw`) has a median error under 0.5 m. GSR v1.3 ships no camera matrices, so this fit is the calibration.
- **ball box %**: frames with a ball box (the ball is often out of shot or hidden).
- **box height**: player and goalkeeper boxes, px at 1080p. The p50 column is the median of the clips' medians; the p10 column is the smallest clip p10.

Zip contents: train: 57 label files, 42750 frames; validation: 58 label files, 43500 frames; test: 49 label files, 36750 frames.
