"""Camera rebuilt from the per-frame image-to-pitch homography (Phase 2). numpy only.

GSR v1.3 gives no camera matrices, only pitch positions for every box's ground point, so each
frame's homography H (image px -> pitch m) is fitted from the boxes (halfturn.gsr) and the camera
is recovered from it, assuming square pixels, no skew and the principal point at the image centre:

    inv(H) ~ K [r1 r2 t]      (pitch plane z = 0)

r1 and r2 must be orthogonal and of equal length; together these fix the focal length f per frame
(least squares in 1/f^2). Single frames can be ill-conditioned (Phase 0: "focal from H fails at
zero pan"), so f is smoothed over the clip with a running median of the well-conditioned frames
before R and t are taken for each frame.

Pitch frame (as in halfturn.synth_geometry): metres, origin at the centre spot, x along the length,
y toward the far touchline, z up. GSR's pitch y grows toward the near (camera) side, so GSR
positions are flipped (y -> -y) on the way in: see to_pitch().
"""
from __future__ import annotations

import numpy as np


def to_pitch(x, y, source: str = "gsr"):
    """GSR (or synthetic) pitch coordinates to the pitch frame used here."""
    return (np.asarray(x, float), -np.asarray(y, float)) if source == "gsr" else (np.asarray(x, float), np.asarray(y, float))


def _centred(H_img2pitch, width, height):
    G = np.linalg.inv(np.asarray(H_img2pitch, float))                 # pitch -> image px
    return np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]]) @ G


def focal_estimate(H_img2pitch, width, height):
    """(f, weight): focal length in px from both constraints, and how well the frame pins it down.

    weight is the squared norm of the constraint coefficients (relative to their size), near 0 when
    the frame cannot fix f. NaN f when the solution is not positive.
    """
    G = _centred(H_img2pitch, width, height)
    G = G / np.linalg.norm(G[:, :2])
    g1, g2 = G[:, 0], G[:, 1]
    # w = 1/f^2:  w (g1x g2x + g1y g2y) + g1z g2z = 0   and   w (|g1xy|^2 - |g2xy|^2) + g1z^2 - g2z^2 = 0
    a = np.array([g1[0] * g2[0] + g1[1] * g2[1], g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2])
    b = np.array([g1[2] * g2[2], g1[2] ** 2 - g2[2] ** 2])
    # after normalising G the a terms are O(1); f is undetermined only when both a terms vanish
    den = float(a @ a)
    if den == 0:
        return float("nan"), 0.0
    w = -float(a @ b) / den
    return (float(1 / np.sqrt(w)) if w > 0 else float("nan")), den


def smooth_focal(f, weight, half_window: int = 12, min_weight: float = 1e-3, f_range=(300.0, 20000.0)):
    """Running median of the well-conditioned per-frame focal estimates; gaps take the clip median."""
    f = np.asarray(f, float)
    ok = np.isfinite(f) & (np.asarray(weight) >= min_weight) & (f >= f_range[0]) & (f <= f_range[1])
    out = np.full_like(f, np.nan)
    if not ok.any():
        return out
    for i in range(len(f)):
        lo, hi = max(0, i - half_window), min(len(f), i + half_window + 1)
        w = f[lo:hi][ok[lo:hi]]
        out[i] = np.median(w) if len(w) else np.nan
    out[~np.isfinite(out)] = np.median(f[ok])
    return out


def pose_from_homography(H_img2pitch, f, width, height):
    """K, R, t (world -> camera, OpenCV: x right, y down, z forward) for a given focal length."""
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ np.linalg.inv(np.asarray(H_img2pitch, float))
    lam = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    # the pitch point at the image centre must lie in front of the camera
    p0 = np.asarray(H_img2pitch, float) @ np.array([width / 2, height / 2, 1.0])
    p0 = p0[:2] / p0[2]
    if (r1 * p0[0] + r2 * p0[1] + t)[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return K, R, t


def camera_centre(R, t):
    return -R.T @ t


def clip_cameras(homographies: dict, width: int, height: int, half_window: int = 12):
    """{frame: (K, R, t, f_raw)} for every frame with a homography; frames are ints from 1."""
    frames = sorted(homographies)
    est = [focal_estimate(homographies[f], width, height) for f in frames]
    f_raw = np.array([e[0] for e in est])
    f_s = smooth_focal(f_raw, np.array([e[1] for e in est]), half_window)
    out = {}
    for f, fr, fs in zip(frames, f_raw, f_s):
        if not np.isfinite(fs):
            continue
        K, R, t = pose_from_homography(homographies[f], fs, width, height)
        out[f] = (K, R, t, fr)
    return out


def pixel_to_plane(K, R, t, uv, z: float = 0.0):
    """Pitch points (N, 3) where the rays through pixels uv (N, 2) meet the horizontal plane at height z."""
    uv = np.atleast_2d(np.asarray(uv, float))
    C = camera_centre(R, t)
    d = (R.T @ (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T)).T
    lam = (z - C[2]) / d[:, 2]
    return C + lam[:, None] * d


def look_at_rotation(K, uv):
    """Rotation (camera <- virtual camera) of a camera turned to look along the ray through pixel uv.

    A lifter sees a tight crop around the player, as if a camera were aimed straight at him; its
    output is in that virtual camera's frame. Keeps the virtual camera's x axis level with the real
    one's (no roll about the ray).
    """
    z = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)
