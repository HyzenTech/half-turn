"""KTH Multiview Football II: the reader on the real zips (skipped when they are not downloaded)."""
from __future__ import annotations

import numpy as np
import pytest

from halfturn import kth
from halfturn.utils import load_config

ZIPS = load_config()["paths"]["kth"] / "zips"
pytestmark = pytest.mark.data


@pytest.mark.skipif(not (ZIPS / "player2sequence1.zip").exists(), reason="KTH not downloaded")
def test_sequence_shapes_and_camera_fit():
    seq = kth.read_sequence(ZIPS / "player2sequence1.zip")
    assert seq.pose3d.shape == (seq.frames, 14, 3)
    assert seq.pose2d.shape == (seq.frames, 3, 14, 2)
    assert seq.cameras.shape == (seq.frames, 3, 2, 4)
    assert all(len(v) == seq.frames for v in seq.images.values())
    err = np.linalg.norm(kth.reproject(seq) - seq.pose2d, axis=-1)
    assert np.median(err) < 10                                # px on 480x640 images


def test_facing_angle_convention():
    # A body facing +x of the camera frame: left side at -z... build it from the definition
    p = np.zeros((14, 3))
    p[kth.J["l_shoulder"]], p[kth.J["r_shoulder"]] = [0, -1, -0.2], [0, -1, 0.2]
    p[kth.J["l_hip"]], p[kth.J["r_hip"]] = [0, 0, -0.15], [0, 0, 0.15]
    p[kth.J["bottom_head"]] = [0, -1.3, 0]
    ang = kth.facing_in_camera(p, np.eye(3))
    # across = -z, up = -y: forward = across x up = (-z) x (-y) = z x y = -x
    assert abs(abs(ang) - 180) < 1e-6
