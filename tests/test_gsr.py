"""Coverage numbers and the ground homography on a small synthetic GSR label file."""
from __future__ import annotations

import numpy as np
import pytest

from halfturn import gsr

# A pitch->image homography that looks like a broadcast camera (focal 3000 px, tilted down)
F, W, H_IMG = 3000.0, 1920, 1080


def _camera():
    # Pan 25 deg, optical axis 20 deg below horizontal. With zero pan the focal length cannot be
    # recovered from a homography (a degenerate case), so the test camera is panned.
    tilt, pan = np.radians(70), np.radians(25)
    R_tilt = np.array([[1, 0, 0], [0, -np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), -np.cos(tilt)]])
    R_pan = np.array([[np.cos(pan), -np.sin(pan), 0], [np.sin(pan), np.cos(pan), 0], [0, 0, 1]])
    R = R_tilt @ R_pan.T
    C = np.array([0.0, -60.0, 20.0])                          # behind the touchline, 20 m up
    K = np.array([[F, 0, W / 2], [0, F, H_IMG / 2], [0, 0, 1]])
    t = -R @ C
    return K @ np.c_[R[:, 0], R[:, 1], t]                     # pitch (x, y, 0) -> image


def _labels(n_frames=10, drop_camera=(3,), ball_frames=(0, 1, 2, 3, 4)):
    G = _camera()
    rng = np.random.default_rng(0)
    images, anns = [], []
    for f in range(n_frames):
        iid = f"9{f:03d}"
        images.append({"image_id": iid, "file_name": f"{f + 1:06d}.jpg", "is_labeled": True,
                       "has_labeled_camera": f not in drop_camera, "width": W, "height": H_IMG})
        for k in range(10):
            px, py = rng.uniform(-30, 30), rng.uniform(-20, 20)
            u = G @ [px, py, 1.0]
            u = u[:2] / u[2]
            h = 120.0 + k
            ann = {"image_id": iid, "track_id": k, "category_id": 1 if k < 9 else 3,
                   "bbox_image": {"x": u[0] - 20, "y": u[1] - h, "w": 40, "h": h, "x_center": u[0]}}
            if f not in drop_camera:
                ann["bbox_pitch_raw"] = {"x_bottom_middle": px, "y_bottom_middle": py}
            anns.append(ann)
        if f in ball_frames:
            anns.append({"image_id": iid, "category_id": 4, "bbox_image": {"x": 1, "y": 1, "w": 5, "h": 5}})
    return {"info": {"name": "SNGS-T", "game_id": "1"}, "images": images, "annotations": anns}


def test_homography_recovers_points_and_focal():
    G = _camera()
    pitch = np.array([[-30, -20], [30, -20], [30, 20], [-30, 20], [0, 0], [10, 5]], float)
    img = np.array([(G @ [x, y, 1])[:2] / (G @ [x, y, 1])[2] for x, y in pitch])
    H = gsr.fit_homography(img, pitch)
    assert np.allclose(gsr.apply_homography(H, img), pitch, atol=1e-6)
    assert gsr.focal_from_homography(H, W, H_IMG) == pytest.approx(F, rel=1e-4)


def test_clip_summary_counts():
    s = gsr.clip_summary(_labels())
    assert s["frames"] == 10
    assert s["frames_camera_flag"] == 9
    assert s["frames_homography_ok"] == 9                    # the frame without pitch positions has no fit
    assert s["frames_ball_box"] == 5
    assert s["player_boxes"] == 90                           # 9 players a frame; the referee is not counted
    assert s["box_h_p50"] == pytest.approx(124.0)
    assert s["homography_err_p50_m"] < 1e-6
    assert s["focal_px_p50"] == pytest.approx(F, rel=1e-4)


def test_coverage_rows_shares_and_all_row():
    a, b = gsr.clip_summary(_labels()), gsr.clip_summary(_labels(ball_frames=()))
    a["split"], b["split"] = "train", "test"
    rows = {r["split"]: r for r in gsr.coverage_rows([b, a])}
    assert list(rows) == ["train", "test", "all"]
    assert rows["train"]["ball_box_%"] == pytest.approx(50.0)
    assert rows["test"]["ball_box_%"] == 0.0
    assert rows["all"]["clips"] == 2 and rows["all"]["frames"] == 20
    assert rows["all"]["homography_ok_%"] == pytest.approx(90.0)
