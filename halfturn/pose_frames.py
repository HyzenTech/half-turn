"""RTMPose-m on every labelled person box of clips stored as folders (Phase 2: the synthetic set).

Runs in the pose environment (Python 3.10, MMPose 1.3.2; see README), on the laptop's CPU or GPU:

    poseenv/bin/python -m halfturn.pose_frames --clips ~/workspace/data/half-turn/synthetic/clips \
        --mmpose-root models/mmpose --pose-ckpt models/ckpt/rtmpose-m.pth --out .../synthetic/pose2d

Each clip folder holds img1/*.jpg and Labels-GameState.json (GSR format). Writes one npz per clip
(track, frame, kpts (N,17,2) COCO px, score (N,17), box (N,4) xyxy) and pose2d.json. Resumable:
clips with an npz already are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from halfturn.pose2d import track_boxes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clips", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="clip names (default: all folders)")
    ap.add_argument("--mmpose-root", required=True)
    ap.add_argument("--pose-config", default="configs/body_2d_keypoint/rtmpose/body8/"
                    "rtmpose-m_8xb256-420e_body8-256x192.py")
    ap.add_argument("--pose-ckpt", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import cv2
    import torch
    from mmpose.apis import inference_topdown, init_model

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(args.mmpose_root)
    try:
        model = init_model(args.pose_config, args.pose_ckpt, device=device)
    finally:
        os.chdir(cwd)

    root = Path(args.clips)
    clips = args.only or sorted(p.name for p in root.iterdir() if (p / "Labels-GameState.json").exists())
    rep_path = out / "pose2d.json"
    report = json.loads(rep_path.read_text()) if rep_path.exists() else {"device": device, "clips": {}}
    for clip in clips:
        if (out / f"{clip}.npz").exists():
            continue
        t = time.time()
        labels = json.loads((root / clip / "Labels-GameState.json").read_text())
        files = [im["file_name"] for im in labels["images"]]
        boxes = track_boxes(labels)
        by_frame: dict[int, list] = {}
        for (f, tr), b in boxes.items():
            by_frame.setdefault(f, []).append((tr, b))
        rows = []
        for f in sorted(by_frame):
            img = cv2.imread(str(root / clip / "img1" / files[f - 1]))
            items = sorted(by_frame[f])
            res = inference_topdown(model, img, bboxes=np.array([b for _, b in items], float), bbox_format="xyxy")
            for (tr, b), r in zip(items, res):
                rows.append((tr, f, r.pred_instances.keypoints[0], r.pred_instances.keypoint_scores[0], b))
        np.savez_compressed(out / f"{clip}.npz", track=np.array([r[0] for r in rows]),
                            frame=np.array([r[1] for r in rows]), kpts=np.array([r[2] for r in rows], np.float32),
                            score=np.array([r[3] for r in rows], np.float32), box=np.array([r[4] for r in rows], np.float32))
        report["clips"][clip] = {"poses": len(rows), "seconds": round(time.time() - t, 1)}
        rep_path.write_text(json.dumps(report, indent=1))
        print(clip, report["clips"][clip], flush=True)


if __name__ == "__main__":
    main()
