import numpy as np

from halfturn.synth_geometry import (J, angle_diff_deg, facing_deg, ground_homography, opencv_camera,
                                     pixel_to_ground, project, wrap_deg)


def blender_look_at(position, target):
    """matrix_world of a Blender camera at position looking at target (local -z forward, +y up)."""
    C, T = np.asarray(position, float), np.asarray(target, float)
    f = (T - C) / np.linalg.norm(T - C)
    right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, -f, C
    return M


def body(yaw_deg):
    """17 joints of a stick figure at the origin facing yaw_deg (counter-clockwise from +x)."""
    j = np.zeros((17, 3))
    a = np.radians(yaw_deg)
    fwd, left = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
    j[J["l_hip"]], j[J["r_hip"]] = 0.1 * left + [0, 0, 1], -0.1 * left + [0, 0, 1]
    j[J["l_shoulder"]], j[J["r_shoulder"]] = 0.2 * left + [0, 0, 1.5], -0.2 * left + [0, 0, 1.5]
    return j, fwd


def test_facing_matches_the_body_direction_all_round():
    for yaw in range(-180, 180, 15):
        j, _ = body(yaw)
        f, fh, fs = facing_deg(j)
        assert angle_diff_deg(f, yaw) < 1e-6 and angle_diff_deg(fh, yaw) < 1e-6 and angle_diff_deg(fs, yaw) < 1e-6


def test_facing_averages_a_twisted_torso():
    j, _ = body(0)
    s, _ = body(40)
    j[J["l_shoulder"]], j[J["r_shoulder"]] = s[J["l_shoulder"]], s[J["r_shoulder"]]
    f, fh, fs = facing_deg(j)
    assert abs(fh) < 1e-6 and abs(fs - 40) < 1e-6 and abs(f - 20) < 1e-6


def test_angle_helpers():
    assert wrap_deg(190) == -170 and angle_diff_deg(170, -170) == 20 and angle_diff_deg(0, 180) == 180


def test_camera_projects_the_target_to_the_centre_and_inverts_on_the_ground():
    W, H = 1920, 1080
    M = blender_look_at([5, -55, 18], [10, 3, 0])
    assert np.isclose(np.linalg.det(M[:3, :3]), 1.0)
    K, R, t = opencv_camera(M, lens_mm=60, sensor_width_mm=36, width=W, height=H)
    assert np.allclose(project(K, R, t, [10, 3, 0]), [W / 2, H / 2])
    # a point nearer the camera is lower in the image, one to the right is to the right
    assert project(K, R, t, [10, 0, 0])[1] > H / 2 and project(K, R, t, [12, 3, 0])[0] > W / 2
    pts = np.array([[0.0, 0.0], [20, -10], [-15, 25]])
    uv = project(K, R, t, np.column_stack([pts, np.zeros(3)]))
    assert np.allclose(pixel_to_ground(K, R, t, uv), pts, atol=1e-6)
    Hm = ground_homography(K, R, t)
    p = np.column_stack([pts, np.ones(3)]) @ Hm.T
    assert np.allclose(p[:, :2] / p[:, 2:], uv)
    f = 60 / 36 * W
    assert np.isclose(K[0, 0], f) and np.isclose(K[1, 1], f)
