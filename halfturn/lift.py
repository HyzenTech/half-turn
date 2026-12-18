"""2D -> 3D with both lifters (Phase 2): MotionBERT-Lite and VideoPose3D (MMPose, 243 frames, CPN-ft).

Runs in the pose environment (Python 3.10, torch 2.1.2, MMPose 1.3.2), CPU is enough:

    poseenv/bin/python -m halfturn.lift --inp lift_input.npz --out lift_output.npz \
        --mmpose-root models/mmpose --motionbert-root models/MotionBERT \
        --motionbert-ckpt models/ckpt/motionbert_lite.bin --videopose-ckpt models/ckpt/videopose3d_243_cpn_ft.pth

Input (written by halfturn.orient): seq (N,) sequence index per row, kpts (N,17,2) COCO px (smoothed,
gaps filled), score (N,17), box (N,4) xyxy; rows of one sequence are consecutive frames at 25 fps.
Output: mb (N,17,3) and vp (N,17,3), H36M order, root-relative, in the lifter's own camera frame
(x right, y down, z away from the camera) of a virtual camera aimed at the player. halfturn.orient
turns that into the pitch frame.

Both lifters were trained on Human3.6M at 50 fps, so each sequence is upsampled to 50 fps (linear)
before lifting and read back at the original frames.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from functools import partial

import numpy as np

from halfturn.smoke import coco_to_h36m, crop_scale, flip_h36m

VP_FIELD = 243
H36M_BOX_CENTRE, H36M_BOX_SCALE = np.array([528.0, 427.0]), 400.0     # MMPose h36m stats_info
H36M_W, H36M_H = 1000.0, 1002.0


def upsample2(x):
    """(T, ...) at 25 fps -> (2T-1, ...) at 50 fps, linear."""
    mid = (x[1:] + x[:-1]) / 2
    out = np.empty((2 * len(x) - 1,) + x.shape[1:], x.dtype)
    out[0::2], out[1::2] = x, mid
    return out


def videopose_inputs(k2d_h36m, box):
    """(T,17,2) H36M px and (T,4) boxes -> (T,17,2) in MMPose's normalised H36M image space."""
    c = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)[:, None]
    s = np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])[:, None, None]
    k = (k2d_h36m - c) / s * H36M_BOX_SCALE + H36M_BOX_CENTRE
    return (k - np.array([H36M_W / 2, H36M_H / 2])) / (H36M_W / 2)


def videopose_windows(k):
    """(T,17,2) -> (T, 34, 243): one edge-padded 243-frame window centred on each frame."""
    T = len(k)
    half = VP_FIELD // 2
    idx = np.clip(np.arange(T)[:, None] + np.arange(-half, half + 1)[None], 0, T - 1)
    w = k[idx]                                                 # (T, 243, 17, 2)
    return w.transpose(0, 2, 3, 1).reshape(T, 34, VP_FIELD)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mmpose-root", required=True)
    ap.add_argument("--videopose-config", default="configs/body_3d_keypoint/video_pose_lift/h36m/"
                    "video-pose-lift_tcn-243frm-supv-cpn-ft_8xb128-200e_h36m.py")
    ap.add_argument("--videopose-ckpt", required=True)
    ap.add_argument("--motionbert-root", required=True)
    ap.add_argument("--motionbert-ckpt", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    import torch
    from mmpose.apis import init_model

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    cwd = os.getcwd()
    os.chdir(args.mmpose_root)
    try:
        vp = init_model(args.videopose_config, args.videopose_ckpt, device=device).eval()
    finally:
        os.chdir(cwd)
    sys.path.insert(0, args.motionbert_root)
    from lib.model.DSTformer import DSTformer
    mb = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4,
                   norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), maxlen=243, num_joints=17)
    ckpt = torch.load(args.motionbert_ckpt, map_location="cpu")
    mb.load_state_dict({k.replace("module.", "", 1): v for k, v in ckpt["model_pos"].items()}, strict=True)
    mb.to(device).eval()

    d = np.load(args.inp)
    seq, kpts, score, box = d["seq"], d["kpts"].astype(np.float64), d["score"].astype(np.float64), d["box"].astype(np.float64)
    out_mb = np.full((len(seq), 17, 3), np.nan, np.float32)
    out_vp = np.full((len(seq), 17, 3), np.nan, np.float32)
    t0 = time.time()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    ends = np.r_[starts[1:], len(seq)]
    for a, b in zip(starts, ends):
        k = coco_to_h36m(np.concatenate([kpts[a:b], score[a:b, :, None]], 2))   # (T,17,3) px + score
        k50 = upsample2(k)
        bx50 = upsample2(box[a:b])
        if len(k50) > 243:
            raise ValueError("sequence longer than MotionBERT's 243 frames")
        with torch.no_grad():
            x = torch.from_numpy(crop_scale(k50).astype(np.float32))[None].to(device)
            y = (mb(x) + flip_h36m(mb(flip_h36m(x)))) / 2
            y = y - y[:, :, :1, :]                                              # root-relative
            out_mb[a:b] = y[0].cpu().numpy()[0::2]
            w = torch.from_numpy(videopose_windows(videopose_inputs(k50[..., :2], bx50)).astype(np.float32)).to(device)
            p = vp.head(vp.extract_feat(w)).cpu().numpy()                      # (T50, 17, 3), root-centred
            out_vp[a:b] = (p - p[:, :1])[0::2]
    np.savez_compressed(args.out, mb=out_mb, vp=out_vp)
    print(f"lifted {len(starts)} sequences, {len(seq)} frames in {time.time() - t0:.1f} s on {device}")


if __name__ == "__main__":
    main()
