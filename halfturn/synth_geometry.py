"""Geometry shared by the Blender build script and the tests: facing angles and camera conversion.

Needs only numpy, because blender/build_synthetic.py imports it inside Blender's own Python.

Pitch frame (the synthetic set's world): metres, origin at the centre spot, x along the length
(toward the right-hand goal as seen from the broadcast camera), y across (positive toward the far
touchline), z up. The camera stands on the y < 0 side. Angles are degrees counter-clockwise from +x.
"""
from __future__ import annotations

import numpy as np

# Human3.6M 17-joint order (MotionBERT's), and the Mixamo bone whose head is each joint.
H36M_JOINTS = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax",
               "neck", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]
MIXAMO_BONE = {"pelvis": "Hips", "r_hip": "RightUpLeg", "r_knee": "RightLeg", "r_ankle": "RightFoot",
               "l_hip": "LeftUpLeg", "l_knee": "LeftLeg", "l_ankle": "LeftFoot", "spine": "Spine1",
               "thorax": "Neck", "neck": "Head", "head": "HeadTop_End", "l_shoulder": "LeftArm",
               "l_elbow": "LeftForeArm", "l_wrist": "LeftHand", "r_shoulder": "RightArm",
               "r_elbow": "RightForeArm", "r_wrist": "RightHand"}
J = {name: i for i, name in enumerate(H36M_JOINTS)}


def wrap_deg(a):
    """Angle(s) wrapped to [-180, 180)."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def angle_diff_deg(a, b):
    """Absolute smallest difference between angles, in [0, 180]."""
    return np.abs(wrap_deg(np.asarray(a, float) - np.asarray(b, float)))


def _forward(left, right):
    """Unit forward direction in the ground plane for a left-to-right line: (L - R) x z-up."""
    d = np.asarray(left, float)[..., :2] - np.asarray(right, float)[..., :2]
    fwd = np.stack([d[..., 1], -d[..., 0]], axis=-1)  # (dx, dy, 0) x (0, 0, 1) = (dy, -dx, 0)
    n = np.linalg.norm(fwd, axis=-1, keepdims=True)
    return fwd / np.where(n == 0, 1, n)


def facing_deg(joints):
    """Body facing of (..., 17, 3) pitch-frame joints: perpendicular to the hip and shoulder lines, averaged.

    Returns (facing, facing_hips, facing_shoulders) in degrees counter-clockwise from +x.
    """
    j = np.asarray(joints, float)
    hips = _forward(j[..., J["l_hip"], :], j[..., J["r_hip"], :])
    shoulders = _forward(j[..., J["l_shoulder"], :], j[..., J["r_shoulder"], :])
    avg = hips + shoulders
    ang = lambda v: np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return wrap_deg(ang(avg)), wrap_deg(ang(hips)), wrap_deg(ang(shoulders))


# Blender's camera looks down its local -z with +y up; OpenCV's looks down +z with +y down.
BLENDER_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def opencv_camera(matrix_world, lens_mm, sensor_width_mm, width, height, shift_x=0.0, shift_y=0.0):
    """K, R, t (world to camera, OpenCV convention, pixels) for a Blender camera with sensor fit horizontal."""
    M = np.asarray(matrix_world, float)
    R_bw = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)    # camera axes in world, scale removed
    C = M[:3, 3]
    R = BLENDER_TO_OPENCV @ R_bw.T
    t = -R @ C
    f = lens_mm / sensor_width_mm * width
    K = np.array([[f, 0.0, width / 2.0 - shift_x * width],
                  [0.0, f, height / 2.0 + shift_y * width],
                  [0.0, 0.0, 1.0]])
    return K, R, t


def project(K, R, t, X):
    """Pixels (..., 2) of world points (..., 3); points behind the camera come back as nan."""
    X = np.asarray(X, float)
    cam = X @ np.asarray(R).T + np.asarray(t)
    z = cam[..., 2:3]
    uv = (cam @ np.asarray(K).T)[..., :2] / np.where(z > 1e-9, z, np.nan)
    return uv


def ground_homography(K, R, t):
    """3x3 H mapping pitch ground points (x, y, 1) to pixels (z = 0 plane)."""
    R = np.asarray(R, float)
    H = np.asarray(K, float) @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, float)])
    return H / H[2, 2]


def pixel_to_ground(K, R, t, uv):
    """Pitch (x, y) where the rays through pixels (..., 2) meet the ground plane."""
    H = ground_homography(K, R, t)
    uv = np.asarray(uv, float)
    p = np.concatenate([uv, np.ones(uv.shape[:-1] + (1,))], axis=-1) @ np.linalg.inv(H).T
    return p[..., :2] / p[..., 2:3]
