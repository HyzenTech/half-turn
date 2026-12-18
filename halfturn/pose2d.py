"""Phase 1: RTMPose-m 2D pose for every reception candidate's window, on Kaggle.

Runs inside the pose environment that the Kaggle notebooks build (Python 3.10, torch 2.1.2,
mmcv 2.1.0, MMPose 1.3.2); notebooks/phase1_kaggle.ipynb embeds this file as it stands.

    python -m halfturn.pose2d --zip test.zip --candidates candidates.json --mmpose-root mmpose \
        --pose-ckpt rtmpose-m.pth --out pose2d/

A candidate's window is window_before frames before its first touch to window_after frames after
(1.5 s and 0.5 s at 25 fps by default). The candidate player's box in each frame comes from the GSR
labels; frames where his track has no box are skipped and counted. Each frame is decoded once for
all the candidates that need it. Output per clip: <clip>.npz with candidate (N,), frame (N,),
kpts (N, 17, 2) COCO pixels, score (N, 17), box (N, 4) xyxy; and pose2d.json with counts and timing.
Frames are read straight out of the split zip, never extracted.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from collections import defaultdict

import numpy as np


def track_boxes(labels: dict) -> dict:
    """{(frame, track_id): (x0, y0, x1, y1)} for people in one Labels-GameState.json (frames from 1)."""
    frame_of = {im["image_id"]: i + 1 for i, im in enumerate(labels["images"])}
    out = {}
    for a in labels["annotations"]:
        if a.get("category_id") in (1, 2, 3) and a.get("bbox_image") and a["image_id"] in frame_of:
            b = a["bbox_image"]
            out[(frame_of[a["image_id"]], a["track_id"])] = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
    return out


def frame_jobs(cands: list[dict], boxes: dict, before: int, after: int, n_frames: int):
    """{frame: [(candidate_id, box)]} for one clip's candidates, and how many window frames had no box."""
    jobs, missing = defaultdict(list), 0
    for c in cands:
        for f in range(max(1, c["frame"] - before), min(n_frames, c["frame"] + after) + 1):
            b = boxes.get((f, c["track_id"]))
            if b is None:
                missing += 1
                continue
            jobs[f].append((c["candidate_id"], b))
    return dict(sorted(jobs.items())), missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 1: RTMPose-m in every candidate's window")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--candidates", required=True, help="JSON list of {candidate_id, clip, frame, track_id}")
    ap.add_argument("--before", type=int, default=38, help="frames before the touch (1.5 s at 25 fps)")
    ap.add_argument("--after", type=int, default=12, help="frames after the touch (0.5 s)")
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
    os.makedirs(args.out, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(args.mmpose_root)
    try:
        model = init_model(args.pose_config, args.pose_ckpt, device=device)
    finally:
        os.chdir(cwd)

    cands = json.load(open(args.candidates))
    by_clip = defaultdict(list)
    for c in cands:
        by_clip[c["clip"]].append(c)
    z = zipfile.ZipFile(args.zip)
    report = {"device": device, "clips": {}, "window": [args.before, args.after]}
    t0 = time.time()
    for clip, cs in sorted(by_clip.items()):
        t = time.time()
        labels = json.loads(z.read(f"{clip}/Labels-GameState.json"))
        files = [im["file_name"] for im in labels["images"]]
        jobs, missing = frame_jobs(cs, track_boxes(labels), args.before, args.after, len(files))
        rows = []
        for f, items in jobs.items():
            jpg = z.read(f"{clip}/{labels['info'].get('im_dir', 'img1')}/{files[f - 1]}")
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            bxs = np.array([b for _, b in items], float)
            res = inference_topdown(model, img, bboxes=bxs, bbox_format="xyxy")
            for (cid, b), r in zip(items, res):
                rows.append((cid, f, r.pred_instances.keypoints[0], r.pred_instances.keypoint_scores[0], b))
        if rows:
            np.savez_compressed(os.path.join(args.out, f"{clip}.npz"),
                                candidate=np.array([r[0] for r in rows]), frame=np.array([r[1] for r in rows]),
                                kpts=np.array([r[2] for r in rows], np.float32),
                                score=np.array([r[3] for r in rows], np.float32),
                                box=np.array([r[4] for r in rows], np.float32))
        report["clips"][clip] = {"candidates": len(cs), "frames_decoded": len(jobs), "poses": len(rows),
                                 "window_frames_without_box": missing, "seconds": round(time.time() - t, 1)}
        print(clip, report["clips"][clip], flush=True)
    report["seconds_total"] = round(time.time() - t0, 1)
    report["poses"] = sum(c["poses"] for c in report["clips"].values())
    report["seconds_per_pose"] = report["seconds_total"] / max(report["poses"], 1)
    with open(os.path.join(args.out, "pose2d.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "clips"}, indent=1))


if __name__ == "__main__":
    main()
