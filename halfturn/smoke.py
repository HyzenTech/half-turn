"""Phase 0 smoke test: a 2D and a 3D skeleton for one player in one SoccerNet GSR clip.

Runs inside the pose environment (Python 3.10, torch 2.1.2, mmcv 2.1.0, MMPose 1.3.2) that
notebooks/phase0_kaggle.ipynb builds on Kaggle; the notebook embeds this file as it stands.

    python -m halfturn.smoke --zip test.zip --mmpose-root mmpose --motionbert-root MotionBERT \
        --pose-ckpt rtmpose-m.pth --lifter-ckpt best_epoch.bin --out smoke/

Frames are read straight out of the split zip (or over HTTP when --zip is a URL), never extracted.
Picks the first clip (or --clip), then the player whose boxes are largest over a run of at least
--frames consecutive frames, and runs RTMPose-m (2D) and MotionBERT-Lite (3D) on that window.
Outputs: kpts2d.npy (T,17,3 COCO, px + score), pose3d.npy (T,17,3 H36M, root-relative),
skeleton_2d.png, skeleton_3d.png and smoke.json. The PNG of the crop shows a broadcast frame:
it stays in the private Kaggle output and is never published.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from functools import partial

import numpy as np

COCO_BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
              (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
# H36M 17: 0 pelvis, 1-3 right hip/knee/ankle, 4-6 left hip/knee/ankle, 7 spine, 8 thorax,
# 9 nose, 10 head, 11-13 left shoulder/elbow/wrist, 14-16 right shoulder/elbow/wrist
H36M_BONES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
              (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
H36M_LEFT = {4, 5, 6, 11, 12, 13}


def coco_to_h36m(k):
    """(T,17,3) COCO keypoints (x, y, score) to H36M order, as MotionBERT expects."""
    y = np.zeros_like(k)
    y[:, 0] = (k[:, 11] + k[:, 12]) / 2          # pelvis = mid-hip
    y[:, 1], y[:, 2], y[:, 3] = k[:, 12], k[:, 14], k[:, 16]
    y[:, 4], y[:, 5], y[:, 6] = k[:, 11], k[:, 13], k[:, 15]
    y[:, 8] = (k[:, 5] + k[:, 6]) / 2            # thorax = mid-shoulder
    y[:, 7] = (y[:, 0] + y[:, 8]) / 2            # spine
    y[:, 9] = k[:, 0]                            # nose
    y[:, 10] = (k[:, 1] + k[:, 2]) / 2           # head ~ mid-eyes (COCO has no head top)
    y[:, 11], y[:, 12], y[:, 13] = k[:, 5], k[:, 7], k[:, 9]
    y[:, 14], y[:, 15], y[:, 16] = k[:, 6], k[:, 8], k[:, 10]
    return y


def crop_scale(motion):
    """MotionBERT's wild-video normalisation (lib/utils/utils_data.crop_scale, scale 1): to [-1, 1]."""
    result = motion.copy()
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion)
    xmin, xmax = valid[:, 0].min(), valid[:, 0].max()
    ymin, ymax = valid[:, 1].min(), valid[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin)
    if scale == 0:
        return np.zeros_like(motion)
    xs, ys = (xmin + xmax - scale) / 2, (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    return np.clip(result, -1, 1)


def flip_h36m(x):
    """MotionBERT's horizontal flip for test-time averaging: x -> -x and left/right joints swapped."""
    left, right = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
    y = x.clone()
    y[..., 0] *= -1
    y[..., left + right, :] = y[..., right + left, :]
    return y


def open_zip(src: str) -> zipfile.ZipFile:
    if src.startswith("http"):
        from halfturn.remote_zip import HTTPRangeFile
        return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(src), buffer_size=1 << 20))
    return zipfile.ZipFile(src)


def pick_window(labels: dict, n_frames: int):
    """(track_id, [image_ids]) of the player with the largest median box over n consecutive frames."""
    frame_no = {im["image_id"]: i for i, im in enumerate(labels["images"])}
    tracks = {}
    for a in labels["annotations"]:
        if a.get("category_id") == 1 and a.get("bbox_image"):
            tracks.setdefault(a["track_id"], {})[frame_no[a["image_id"]]] = a["bbox_image"]["h"]
    best = None
    for tid, hs in tracks.items():
        frames = sorted(hs)
        run = [frames[0]]
        for f in frames[1:] + [None]:
            if f is not None and f == run[-1] + 1:
                run.append(f)
                continue
            for start in range(0, len(run) - n_frames + 1, max(1, n_frames // 2)):
                win = run[start:start + n_frames]
                score = float(np.median([hs[i] for i in win]))
                if best is None or score > best[0]:
                    best = (score, tid, win)
            if f is not None:
                run = [f]
    if best is None:
        raise RuntimeError(f"no player is visible for {n_frames} consecutive frames")
    ids = [labels["images"][i]["image_id"] for i in best[2]]
    return best[1], ids, best[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 0 smoke test: one player's 2D and 3D skeleton")
    ap.add_argument("--zip", required=True, help="GSR split zip (path or URL)")
    ap.add_argument("--clip", default=None, help="clip name, e.g. SNGS-116 (default: first in the zip)")
    ap.add_argument("--frames", type=int, default=50, help="window length (50 = 2 s at 25 fps)")
    ap.add_argument("--mmpose-root", required=True, help="MMPose v1.3.2 source tree (for its configs)")
    ap.add_argument("--pose-config", default="configs/body_2d_keypoint/rtmpose/body8/"
                    "rtmpose-m_8xb256-420e_body8-256x192.py")
    ap.add_argument("--pose-ckpt", required=True)
    ap.add_argument("--motionbert-root", required=True)
    ap.add_argument("--lifter-ckpt", required=True, help="MotionBERT-Lite pose3d best_epoch.bin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import cv2
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    report = {"device": device, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None}
    t0 = time.time()

    # 1. Labels and the player window
    z = open_zip(args.zip)
    label_files = sorted(n for n in z.namelist() if n.endswith("Labels-GameState.json"))
    name = next(n for n in label_files if args.clip is None or n.startswith(args.clip + "/"))
    clip_dir = name.rsplit("/", 1)[0]
    labels = json.loads(z.read(name))
    track, ids, median_h = pick_window(labels, args.frames)
    files = {im["image_id"]: im["file_name"] for im in labels["images"]}
    boxes = {a["image_id"]: a["bbox_image"] for a in labels["annotations"] if a.get("track_id") == track}
    report.update(clip=labels["info"].get("name", clip_dir), track_id=track, frames=len(ids),
                  first_image_id=ids[0], median_box_h_px=median_h)

    # 2. 2D pose: RTMPose-m, top-down on the label boxes
    import mmpose
    from mmpose.apis import inference_topdown, init_model
    cwd = os.getcwd()
    os.chdir(args.mmpose_root)              # the config names its base files relative to the tree
    try:
        pose_model = init_model(args.pose_config, args.pose_ckpt, device=device)
    finally:
        os.chdir(cwd)
    report["mmpose"] = mmpose.__version__
    kpts, frames_bgr = [], {}
    t2d = time.time()
    for iid in ids:
        jpg = z.read(f"{clip_dir}/{labels['info'].get('im_dir', 'img1')}/{files[iid]}")
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        b = boxes[iid]
        bbox = np.array([[b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]], float)
        res = inference_topdown(pose_model, img, bboxes=bbox, bbox_format="xyxy")[0]
        k = res.pred_instances.keypoints[0]
        s = res.pred_instances.keypoint_scores[0]
        kpts.append(np.c_[k, s])
        if iid == ids[len(ids) // 2]:
            frames_bgr[iid] = img
    report["seconds_2d_per_frame"] = (time.time() - t2d) / len(ids)
    kpts = np.asarray(kpts, np.float32)                       # (T, 17, 3) COCO px + score
    np.save(os.path.join(args.out, "kpts2d.npy"), kpts)
    report["mean_keypoint_score"] = float(kpts[..., 2].mean())

    # 3. 3D pose: MotionBERT-Lite on the H36M-ordered, normalised window
    sys.path.insert(0, args.motionbert_root)
    from lib.model.DSTformer import DSTformer
    lifter = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8,
                       mlp_ratio=4, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                       maxlen=243, num_joints=17)
    ckpt = torch.load(args.lifter_ckpt, map_location="cpu")
    state = {k.replace("module.", "", 1): v for k, v in ckpt["model_pos"].items()}
    lifter.load_state_dict(state, strict=True)
    lifter.to(device).eval()
    x = torch.from_numpy(crop_scale(coco_to_h36m(kpts)).astype(np.float32))[None].to(device)
    t3d = time.time()
    with torch.no_grad():
        y = (lifter(x) + flip_h36m(lifter(flip_h36m(x)))) / 2
    y = y - y[:, :, :1, :]       # root-relative: the "global" checkpoint does not centre on the pelvis
    report["seconds_3d_window"] = time.time() - t3d
    pose3d = y[0].cpu().numpy()                                # (T, 17, 3): x right, y down, z away from camera
    np.save(os.path.join(args.out, "pose3d.npy"), pose3d)
    # Sanity values, not a result: chest direction in camera space (z < 0 = toward the camera),
    # and how much each bone's length varies over the window (a rigid body would give 0)
    across = (pose3d[:, 11] - pose3d[:, 14]) + (pose3d[:, 4] - pose3d[:, 1])     # right -> left
    fwd = np.cross(across, np.array([0.0, -1.0, 0.0]))                           # x (across, up)
    report["facing_z_median"] = float(np.median(fwd[:, 2] / np.linalg.norm(fwd, axis=1)))
    lens = np.array([[np.linalg.norm(f[i] - f[j]) for i, j in H36M_BONES] for f in pose3d])
    report["bone_length_cv_max"] = float((lens.std(0) / lens.mean(0)).max())

    # 4. Drawings of the middle frame
    mid = len(ids) // 2
    iid = ids[mid]
    b, img = boxes[iid], frames_bgr[iid]
    pad = int(0.6 * max(b["w"], b["h"]))
    x0, y0 = max(0, int(b["x"]) - pad), max(0, int(b["y"]) - pad)
    x1, y1 = min(img.shape[1], int(b["x"] + b["w"]) + pad), min(img.shape[0], int(b["y"] + b["h"]) + pad)
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.imshow(img[y0:y1, x0:x1, ::-1])
    k = kpts[mid]
    for i, j in COCO_BONES:                  # COCO: odd joints are the left side
        side = "#2e86ab" if i % 2 and j % 2 else ("#e4572e" if not (i % 2 or j % 2) else "#888888")
        ax.plot([k[i, 0] - x0, k[j, 0] - x0], [k[i, 1] - y0, k[j, 1] - y0], lw=2, color=side)
    ax.scatter(k[:, 0] - x0, k[:, 1] - y0, s=10, c="white", edgecolors="black", linewidths=0.5)
    ax.set_title(f"{report['clip']} track {track}, 2D (RTMPose-m)\nblue = left side", fontsize=9)
    ax.axis("off")
    fig.savefig(os.path.join(args.out, "skeleton_2d.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    p = pose3d[mid]
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    for i, j in H36M_BONES:
        ax.plot([p[i, 0], p[j, 0]], [p[i, 2], p[j, 2]], [-p[i, 1], -p[j, 1]], lw=2,
                color="#2e86ab" if (i in H36M_LEFT or j in H36M_LEFT) else "#e4572e")
    ax.set_xlabel("x (right)")
    ax.set_ylabel("z (away from camera)")
    ax.set_zlabel("up")
    lim = np.abs(p).max()
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=15, azim=-70)
    ax.set_title(f"{report['clip']} track {track}, 3D (MotionBERT-Lite)\nblue = left side", fontsize=9)
    fig.savefig(os.path.join(args.out, "skeleton_3d.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    report["seconds_total"] = time.time() - t0
    with open(os.path.join(args.out, "smoke.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
