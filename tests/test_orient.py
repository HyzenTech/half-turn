"""Camera from homography, facing in the pitch frame, body shape."""
import numpy as np

from halfturn import camera as cam
from halfturn.orient import body_shape, circular_mean_deg, facing_2d, facing_3d, goal_direction_deg
from halfturn.synth_geometry import angle_diff_deg, facing_deg, ground_homography, project


def _camera(f=3000.0, pan=10.0, tilt=12.0, C=(2.0, -50.0, 14.0)):
    """A broadcast-like camera on the near side (y < 0), looking across the pitch."""
    p, t_ = np.radians(pan), np.radians(tilt)
    fwd = np.array([np.sin(p) * np.cos(t_), np.cos(p) * np.cos(t_), -np.sin(t_)])   # toward +y, down
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])                 # rows: camera axes in world
    K = np.array([[f, 0, 960.0], [0, f, 540.0], [0, 0, 1.0]])
    return K, R, -R @ np.asarray(C, float)


def _person(facing, at=(5.0, 3.0)):
    """H36M-like joints for a person at `at` facing `facing` degrees: hips at 0.95 m, shoulders at 1.4 m."""
    a = np.radians(facing)
    left = np.array([-np.sin(a), np.cos(a), 0.0])    # his left: facing turned 90 deg counter-clockwise
    J = np.zeros((17, 3))
    base = np.array([at[0], at[1], 0.0])
    J[0] = base + [0, 0, 0.95]
    J[4], J[1] = J[0] + 0.15 * left, J[0] - 0.15 * left
    J[11], J[14] = base + [0, 0, 1.4] + 0.2 * left, base + [0, 0, 1.4] - 0.2 * left
    J[8] = base + [0, 0, 1.45]
    J[10] = base + [0, 0, 1.75]
    for j in (2, 3, 5, 6, 7, 9, 12, 13, 15, 16):
        J[j] = J[0]
    return J


def test_camera_is_recovered_from_its_ground_homography():
    K, R, t = _camera()
    H = np.linalg.inv(ground_homography(K, R, t))     # image -> pitch
    f, w = cam.focal_estimate(H, 1920, 1080)
    assert abs(f - 3000) < 1e-3 and w > 0.01
    cams = cam.clip_cameras({1: H, 2: H, 3: H}, 1920, 1080)
    K2, R2, t2, _ = cams[2]
    assert np.allclose(R2, R, atol=1e-6) and np.allclose(t2, t, atol=1e-4)
    assert cam.camera_centre(R2, t2)[2] > 0


def test_pixel_to_plane_inverts_projection_and_look_at_aims_the_camera():
    K, R, t = _camera()
    X = np.array([[4.0, 6.0, 1.4], [-10.0, 0.0, 1.4]])
    uv = project(K, R, t, X)
    assert np.allclose(cam.pixel_to_plane(K, R, t, uv, 1.4), X, atol=1e-6)
    Rv = cam.look_at_rotation(K, uv[0])
    ray = np.linalg.inv(K) @ np.r_[uv[0], 1]
    assert np.allclose(Rv @ [0, 0, 1], ray / np.linalg.norm(ray)) and np.allclose(Rv.T @ Rv, np.eye(3))


def test_2d_and_3d_facing_are_exact_on_exact_input():
    K, R, t = _camera()
    for facing in (-150.0, -60.0, 0.0, 45.0, 100.0, 179.0):
        J = _person(facing)
        coco = np.zeros((17, 2))
        uv = project(K, R, t, J[[11, 14, 4, 1]])
        coco[[5, 6, 11, 12]] = uv
        f2, f2hs = facing_2d(K, R, t, coco, 1.4, 0.95)
        assert angle_diff_deg(f2, facing) < 1e-6 and angle_diff_deg(f2hs, facing) < 1e-6
        pelvis = project(K, R, t, J[[0]])[0]
        X_v = (cam.look_at_rotation(K, pelvis).T @ R @ (J - J[0]).T).T      # what a perfect lifter returns
        assert angle_diff_deg(facing_3d(X_v, K, R, pelvis), facing) < 1e-6
        assert angle_diff_deg(facing_deg(J)[0], facing) < 1e-6


def test_body_shape_goal_direction_and_circular_mean():
    assert body_shape(30) == "open" and body_shape(-90) == "half" and body_shape(170) == "closed"
    assert body_shape(59.9) == "open" and body_shape(120.1) == "closed"
    assert goal_direction_deg("left", 0, 0, 52.5) == 0 and abs(goal_direction_deg("right", 0, 0, 52.5)) == 180
    assert abs(goal_direction_deg("left", 52.5, -10, 52.5) - 90) < 1e-9
    assert angle_diff_deg(circular_mean_deg([179, -179]), 180) < 1e-9
    assert np.isnan(circular_mean_deg([np.nan]))
    assert cam.to_pitch(1, 2, "gsr")[1] == -2 and cam.to_pitch(1, 2, "synthetic")[1] == 2
