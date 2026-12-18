"""KTH Multiview Football Dataset II, 3D part: reader and the Phase 0 check.

    python -m halfturn.kth        # verify the four sequences, write results/kth_check.md

Read straight from the downloaded zips in <kth>/zips/ (nothing is extracted). Each sequence has
3 synchronised views, 14 joints, a 3D pose per frame (positions3d.txt, 3xNxT) and a 2x4 affine
camera per view and frame (cameras.txt, 2x4xCxT), stored one number per line in MATLAB
(column-major) order; see code3d.zip CodeRelease/readme.txt. The 3D frame is the reconstruction's
own, not the pitch, so check 2 compares body facing in each camera's frame.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JOINTS = ["r_ankle", "r_knee", "r_hip", "l_hip", "l_knee", "l_ankle", "r_wrist", "r_elbow",
          "r_shoulder", "l_shoulder", "l_elbow", "l_wrist", "bottom_head", "top_head"]
J = {n: i for i, n in enumerate(JOINTS)}
N_JOINTS, N_CAMERAS = 14, 3
SEQUENCES = {"player1sequence1": "walking around", "player1sequence2": "scoring a goal",
             "player2sequence1": "running and stepping sideways", "player2sequence2": "sliding tackle"}


def _load(z: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.loadtxt(io.BytesIO(z.read(name)))


@dataclass
class Sequence:
    name: str
    pose3d: np.ndarray      # (T, 14, 3)
    pose2d: np.ndarray      # (T, 3, 14, 2) px, per camera
    cameras: np.ndarray     # (T, 3, 2, 4) affine
    images: dict            # camera (1-3) -> sorted image names in the zip

    @property
    def frames(self) -> int:
        return len(self.pose3d)


def read_sequence(zip_path: Path | str) -> Sequence:
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    root = next(n for n in names if n.endswith("positions3d.txt")).rsplit("/", 1)[0]
    b = _load(z, f"{root}/positions3d.txt")
    a = _load(z, f"{root}/positions2d.txt")
    m = _load(z, f"{root}/cameras.txt")
    T = len(b) // (3 * N_JOINTS)
    pose3d = b.reshape(3, N_JOINTS, T, order="F").transpose(2, 1, 0)
    pose2d = a.reshape(2, N_JOINTS, N_CAMERAS, T, order="F").transpose(3, 2, 1, 0)
    cams = m.reshape(2, 4, N_CAMERAS, T, order="F").transpose(3, 2, 0, 1)
    images = {c: sorted(n for n in names if n.startswith(f"{root}/Camera {c}/") and n.endswith(".png"))
              for c in range(1, N_CAMERAS + 1)}
    return Sequence(Path(zip_path).stem, pose3d, pose2d, cams, images)


def reproject(seq: Sequence) -> np.ndarray:
    """(T, 3, 14, 2): the 3D pose through each frame's affine camera."""
    X = np.concatenate([seq.pose3d, np.ones((*seq.pose3d.shape[:2], 1))], axis=-1)   # (T,14,4)
    return np.einsum("tcij,tnj->tcni", seq.cameras, X)


def camera_rotation(P: np.ndarray) -> np.ndarray:
    """3x3 rotation from a 2x4 scaled-orthographic camera: its two rows, normalised, and their cross."""
    r1, r2 = P[0, :3], P[1, :3]
    r1 = r1 / np.linalg.norm(r1)
    r2 = r2 - r1 * (r1 @ r2)
    r2 = r2 / np.linalg.norm(r2)
    return np.stack([r1, r2, np.cross(r1, r2)])


def facing_in_camera(pose3d: np.ndarray, R: np.ndarray) -> float:
    """True body-facing angle (deg) in a camera's frame, from the 3D hips and shoulders.

    Facing is perpendicular to the averaged right-to-left hip and shoulder lines, in the ground
    plane of the camera frame (image x and depth). 0 = facing the camera's right (+x), angles
    counter-clockwise seen from above. Phase 2 compares the tool's angle with this one.
    """
    p = pose3d @ R.T
    across = (p[J["l_shoulder"]] - p[J["r_shoulder"]]) + (p[J["l_hip"]] - p[J["r_hip"]])
    up = (p[J["bottom_head"]] - (p[J["l_hip"]] + p[J["r_hip"]]) / 2)
    up = up / np.linalg.norm(up)
    fwd = np.cross(across, up)
    return float(np.degrees(np.arctan2(fwd[2], fwd[0])))


def check(seq: Sequence) -> dict:
    rep = reproject(seq)
    err = np.linalg.norm(rep - seq.pose2d, axis=-1)                    # (T, 3, 14) px
    rows = seq.cameras[..., :3]                                         # (T, 3, 2, 3)
    n1, n2 = np.linalg.norm(rows[..., 0, :], axis=-1), np.linalg.norm(rows[..., 1, :], axis=-1)
    cos = np.abs(np.einsum("tci,tci->tc", rows[..., 0, :], rows[..., 1, :])) / (n1 * n2)
    bones = [("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
             ("r_shoulder", "r_elbow"), ("l_shoulder", "l_elbow")]
    lens = np.array([[np.linalg.norm(p[J[a]] - p[J[b]]) for a, b in bones] for p in seq.pose3d])
    facing = np.array([[facing_in_camera(seq.pose3d[t], camera_rotation(seq.cameras[t, c]))
                        for c in range(N_CAMERAS)] for t in range(seq.frames)])
    return {
        "sequence": seq.name,
        "action": SEQUENCES.get(seq.name, ""),
        "frames": seq.frames,
        "views": seq.cameras.shape[1],
        "joints": seq.pose3d.shape[1],
        "images_per_view": [len(seq.images[c]) for c in sorted(seq.images)],
        "reproj_err_px_p50": float(np.median(err)),
        "reproj_err_px_p95": float(np.percentile(err, 95)),
        "camera_rows_cos_max": float(cos.max()),          # 0 = rows orthogonal (scaled orthographic)
        "camera_rows_scale_ratio_max": float(np.max(np.maximum(n1 / n2, n2 / n1))),
        "limb_length_cv_max": float((lens.std(0) / lens.mean(0)).max()),
        "facing_range_deg": float(np.ptp(np.unwrap(np.radians(facing[:, 0])) * 180 / np.pi)),
    }


def main():
    import pandas as pd
    from halfturn.utils import REPO_ROOT, load_config
    zips = load_config()["paths"]["kth"] / "zips"
    rows = [check(read_sequence(zips / f"{name}.zip")) for name in SEQUENCES]
    df = pd.DataFrame(rows)
    first = read_sequence(zips / "player2sequence1.zip")
    z = zipfile.ZipFile(zips / "player2sequence1.zip")
    from PIL import Image
    size = Image.open(io.BytesIO(z.read(first.images[1][0]))).size
    md = ["# KTH Multiview Football II: Phase 0 check", "",
          "Built by `python -m halfturn.kth` from the zips in ~/workspace/data/half-turn/kth/zips/ "
          "(not extracted, not in git).", "",
          df.to_markdown(index=False, floatfmt=".3f"), "",
          f"- Images are {size[0]}x{size[1]} px PNG, one per view and frame.",
          "- **reproj_err_px**: the 3D pose through each frame's camera against the hand-marked 2D "
          "joints. The 3D truth was itself reconstructed from those marks (Burenius et al., 2011), "
          "so this is its own fit, not an independent accuracy.",
          "- **camera_rows_cos_max** near 0 and **scale_ratio** near 1: the 2x4 cameras are scaled "
          "orthographic, so each has a clean rotation and body facing can be measured in its frame.",
          "- **limb_length_cv_max**: how much a limb's 3D length varies over the sequence.",
          "- **facing_range_deg**: how far the true facing turns in view 1 over the sequence.",
          ""]
    (REPO_ROOT / "results" / "kth_check.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
