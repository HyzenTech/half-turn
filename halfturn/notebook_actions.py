"""Build notebooks/actions_kaggle.ipynb: 2D pose in the labelling pack's windows, all three splits (step C2).

    python -m halfturn.notebook_actions      # after `python -m halfturn.pack_actions`

The v1.1 notebook (halfturn/notebook_v11.py: same pinned pose environment, RTMPose-m checkpoint and the
unchanged halfturn/pose2d.py) with its own intro and output folder, on the train, validation and test zips.
Only the pack's 440 windows are run (each 1.0 s before the moment to 0.6 s after, plus 0.5 s each side for
smoothing). The candidate lists carry ids, clips, frames and track ids only: never the finder's guess.
Saved without outputs.
"""
from __future__ import annotations

import json

import nbformat as nbf

from halfturn.notebook_v11 import GSR_VALID_BYTES, build as build_v11
from halfturn.notebook import GSR_TEST_BYTES
from halfturn.utils import REPO_ROOT

NOTEBOOK = REPO_ROOT / "notebooks" / "actions_kaggle.ipynb"
GSR_TRAIN_BYTES = 9755097159           # train.zip on Hugging Face, from a HEAD request on 2026-12-20
ZIP_BYTES = {"train": GSR_TRAIN_BYTES, "validation": GSR_VALID_BYTES, "test": GSR_TEST_BYTES}
KERNEL = "hyzentech/half-turn-actions"
RUN = "actions"


def pack_candidates(cfg) -> dict[str, list[dict]]:
    """The built pack's windows by split, as halfturn.pose2d reads them (frame = the moment)."""
    from halfturn.pack_actions import out_dir
    key = json.loads((out_dir(cfg) / "key.json").read_text())
    by = {s: [] for s in cfg["actions"]["splits"]}
    for k in key:
        by[k["split"]].append({"candidate_id": k["candidate_id"], "clip": k["clip"], "frame": k["moment"],
                               "track_id": k["track_id"]})
    return {s: sorted(c, key=lambda c: (c["clip"], c["frame"], c["track_id"])) for s, c in by.items()}


def frames_before_after(cfg) -> tuple[int, int]:
    from halfturn.actions import window_frames
    before, after = window_frames(cfg)
    pad = int(round(cfg["actions"]["pad_s"] * cfg["gsr"]["fps"]))
    return before + pad, after + pad


def build(cfg) -> nbf.NotebookNode:
    cands = pack_candidates(cfg)
    before, after = frames_before_after(cfg)
    zips = {s: cfg["gsr"]["zips"][s] for s in cands}
    intro = f"""
# Half-Turn action classifier on Kaggle: 2D pose in the labelling windows

Private run for Project 4 (Half-Turn), classifier step C2 (docs/classifier-plan.md). It saves only small results
(keypoints, no frames):

1. Downloads the SoccerNet GSR **train, validation and test splits** ({", ".join(zips.values())}) to `/tmp`, which
   is not saved.
2. Runs RTMPose-m (2D pose) on the player in each of the labelling pack's windows, {before} frames before the
   moment to {after} after: {", ".join(f"{s} {len(c)}" for s, c in cands.items())} windows. The windows come from
   the GSR labels on the laptop (`python -m halfturn.pack_actions`); no action label or guess is in this notebook.

**Settings**: Accelerator *GPU T4*, Internet *on*. Outputs go to `/kaggle/working/{RUN}/`. Keep this notebook
**private**.
"""
    return build_v11(cands, zips, before, after, intro=intro, out_name=RUN, zip_bytes=ZIP_BYTES)


def main():
    from halfturn.actions import config
    cfg = config()
    nb = build(cfg)
    nbf.validate(nb)
    nbf.write(nb, NOTEBOOK)
    c = pack_candidates(cfg)
    print(f"wrote {NOTEBOOK.relative_to(REPO_ROOT)}: {len(nb.cells)} cells; window {frames_before_after(cfg)}; "
          + ", ".join(f"{s} {len(v)}" for s, v in c.items()))


if __name__ == "__main__":
    main()
