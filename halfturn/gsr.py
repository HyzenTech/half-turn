"""SoccerNet GSR labels: per-clip coverage and the per-frame ground homography.

Needs only numpy and the standard library, because notebooks/phase0_kaggle.ipynb embeds this file
as it stands (tests/test_notebook.py checks the copy is identical).

GSR v1.3 labels (Labels-GameState.json, one per 30-second clip at 25 fps) have no camera matrices.
Each person and the ball has a box in the image ("bbox_image") and a ground position on the pitch
in metres ("bbox_pitch_raw", the direct camera projection; "bbox_pitch" is a corrected copy).
The bottom-middle of each box and its pitch position are point pairs on the ground plane, so a
frame's calibration is rebuilt as the homography that maps one onto the other.
"""
from __future__ import annotations

import json

import numpy as np

PLAYER, GOALKEEPER, REFEREE, BALL = 1, 2, 3, 4
PEOPLE = (PLAYER, GOALKEEPER, REFEREE)


def fit_homography(src, dst):
    """Least-squares homography (DLT) mapping src points (image px) to dst points (pitch m)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4:
        raise ValueError("a homography needs at least 4 point pairs")
    # Normalise both point sets for a well-conditioned fit
    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    Ts, Td = norm(src), norm(dst)
    s = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2]
    d = (np.c_[dst, np.ones(len(dst))] @ Td.T)[:, :2]
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def apply_homography(H, pts):
    pts = np.asarray(pts, float)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:]


def focal_from_homography(H, width, height):
    """Focal length in px implied by an image->pitch homography, principal point at the image centre.

    The pitch->image map is K [r1 r2 t]; r1 and r2 are orthogonal, which fixes f. NaN when the
    geometry does not allow it (for example a camera looking straight down).
    """
    G = np.linalg.inv(np.asarray(H, float))
    G = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]]) @ G
    g1, g2 = G[:, 0], G[:, 1]
    den = g1[2] * g2[2]
    if abs(den) < 1e-15:
        return float("nan")
    f2 = -(g1[0] * g2[0] + g1[1] * g2[1]) / den
    return float(np.sqrt(f2)) if f2 > 0 else float("nan")


def ground_point(ann):
    """(image px, pitch m) for an annotation's ground contact: bottom-middle of its box."""
    b, p = ann["bbox_image"], ann["bbox_pitch_raw"]
    return (b["x_center"], b["y"] + b["h"]), (p["x_bottom_middle"], p["y_bottom_middle"])


def frame_homographies(labels, min_points=6):
    """{image_id: (H, median error m, n points)} for every frame with enough people on the ground."""
    pairs = {}
    for a in labels["annotations"]:
        if a.get("category_id") in PEOPLE and a.get("bbox_pitch_raw") and a.get("bbox_image"):
            pairs.setdefault(a["image_id"], []).append(ground_point(a))
    out = {}
    for iid, pp in pairs.items():
        if len(pp) < min_points:
            continue
        src = np.array([s for s, _ in pp], float)
        dst = np.array([d for _, d in pp], float)
        H = fit_homography(src, dst)
        err = np.linalg.norm(apply_homography(H, src) - dst, axis=1)
        out[iid] = (H, float(np.median(err)), len(pp))
    return out


def clip_summary(labels, homography_ok_m=0.5, min_points=6):
    """One clip's coverage numbers. Label files only: no images are read."""
    info = labels.get("info", {})
    images = labels["images"]
    width = images[0].get("width", 1920) if images else 1920
    height = images[0].get("height", 1080) if images else 1080
    n = len(images)
    ball_frames = {a["image_id"] for a in labels["annotations"] if a.get("category_id") == BALL}
    heights = [a["bbox_image"]["h"] for a in labels["annotations"]
               if a.get("category_id") in (PLAYER, GOALKEEPER) and a.get("bbox_image")]
    homs = frame_homographies(labels, min_points)
    good = [v for v in homs.values() if v[1] < homography_ok_m]
    focals = [focal_from_homography(H, width, height) for H, _, _ in good]
    focals = [f for f in focals if np.isfinite(f)]
    pct = lambda xs, q: float(np.percentile(xs, q)) if len(xs) else float("nan")
    return {
        "clip": info.get("name"),
        "game_id": info.get("game_id"),
        "action_class": info.get("action_class"),
        "frames": n,
        "frames_labeled": sum(bool(im.get("is_labeled")) for im in images),
        "frames_camera_flag": sum(bool(im.get("has_labeled_camera")) for im in images),
        "frames_homography_ok": len(good),
        "frames_ball_box": sum(im["image_id"] in ball_frames for im in images),
        "player_boxes": len(heights),
        "box_h_p10": pct(heights, 10),
        "box_h_p50": pct(heights, 50),
        "box_h_p90": pct(heights, 90),
        "box_h_under_80": int(sum(h < 80 for h in heights)),
        "homography_err_p50_m": pct([v[1] for v in homs.values()], 50),
        "focal_px_p50": pct(focals, 50),
    }


def coverage_rows(summaries):
    """Per-split coverage table from clip summaries (each with a 'split' key), plus an 'all' row."""
    order = ["train", "validation", "test", "challenge"]
    splits = sorted({s["split"] for s in summaries}, key=lambda x: (order.index(x) if x in order else 99, x))
    rows = []
    for name in splits + ["all"]:
        group = [s for s in summaries if name == "all" or s["split"] == name]
        if not group:
            continue
        frames = sum(s["frames"] for s in group)
        boxes = sum(s["player_boxes"] for s in group)
        rows.append({
            "split": name,
            "clips": len(group),
            "games": len({s["game_id"] for s in group}),
            "frames": frames,
            "camera_flag_%": 100 * sum(s["frames_camera_flag"] for s in group) / frames,
            "homography_ok_%": 100 * sum(s["frames_homography_ok"] for s in group) / frames,
            "ball_box_%": 100 * sum(s["frames_ball_box"] for s in group) / frames,
            "player_boxes": boxes,
            # weighted median of clip medians is not a median; report the spread of clip medians instead
            "box_h_p50_median_px": float(np.median([s["box_h_p50"] for s in group])),
            "box_h_p10_min_px": float(np.min([s["box_h_p10"] for s in group])),
            "box_h_under_80_%": 100 * sum(s["box_h_under_80"] for s in group) / max(boxes, 1),
        })
    return rows


def load_labels(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return json.loads(path_or_bytes)
    with open(path_or_bytes) as f:
        return json.load(f)
