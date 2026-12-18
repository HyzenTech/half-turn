# KTH Multiview Football II: Phase 0 check

Built by `python -m halfturn.kth` from the zips in ~/workspace/data/half-turn/kth/zips/ (not extracted, not in git).

| sequence         | action                        |   frames |   views |   joints | images_per_view   |   reproj_err_px_p50 |   reproj_err_px_p95 |   camera_rows_cos_max |   camera_rows_scale_ratio_max |   limb_length_cv_max |   facing_range_deg |
|:-----------------|:------------------------------|---------:|--------:|---------:|:------------------|--------------------:|--------------------:|----------------------:|------------------------------:|---------------------:|-------------------:|
| player1sequence1 | walking around                |      180 |       3 |       14 | [180, 180, 180]   |               4.220 |               9.764 |                 0.011 |                         1.002 |                0.084 |             36.396 |
| player1sequence2 | scoring a goal                |      175 |       3 |       14 | [175, 175, 175]   |               5.704 |              17.791 |                 0.012 |                         1.000 |                0.140 |            285.147 |
| player2sequence1 | running and stepping sideways |      214 |       3 |       14 | [214, 214, 214]   |               5.703 |              13.626 |                 0.010 |                         1.003 |                0.093 |            191.057 |
| player2sequence2 | sliding tackle                |      230 |       3 |       14 | [230, 230, 230]   |               3.293 |               9.628 |                 0.001 |                         1.000 |                0.141 |            522.204 |

- Images are 480x640 px PNG, one per view and frame.
- **reproj_err_px**: the 3D pose through each frame's camera against the hand-marked 2D joints. The 3D truth was itself reconstructed from those marks (Burenius et al., 2011), so this is its own fit, not an independent accuracy.
- **camera_rows_cos_max** near 0 and **scale_ratio** near 1: the 2x4 cameras are scaled orthographic, so each has a clean rotation and body facing can be measured in its frame.
- **limb_length_cv_max**: how much a limb's 3D length varies over the sequence.
- **facing_range_deg**: how far the true facing turns in view 1 over the sequence.
