"""Build notebooks/actions_kaggle.ipynb: 2D pose in the labelling pack's windows, all three splits (step C2).

    python -m halfturn.notebook_actions      # after `python -m halfturn.pack_actions`
    python -m halfturn.notebook_actions --run actions_topup --skip-done actions   # only windows not posed in run "actions"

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


def posed_ids(cfg, run: str) -> set[str]:
    """Candidate ids that already have 2D pose in a pulled run's outputs."""
    import numpy as np
    out = set()
    for npz in (cfg["paths"]["kaggle_out"] / run / "pose2d").rglob("SNGS-*.npz"):
        out |= {str(c) for c in np.unique(np.load(npz)["candidate"])}
    return out


def pack_candidates(cfg, skip: set[str] | None = None) -> dict[str, list[dict]]:
    """The built pack's windows by split, as halfturn.pose2d reads them (frame = the moment); ids in skip left out."""
    from halfturn.pack_actions import out_dir
    key = json.loads((out_dir(cfg) / "key.json").read_text())
    by = {s: [] for s in cfg["actions"]["splits"]}
    for k in key:
        if skip and k["candidate_id"] in skip:
            continue
        by[k["split"]].append({"candidate_id": k["candidate_id"], "clip": k["clip"], "frame": k["moment"],
                               "track_id": k["track_id"]})
    return {s: sorted(c, key=lambda c: (c["clip"], c["frame"], c["track_id"])) for s, c in by.items()}


def frames_before_after(cfg) -> tuple[int, int]:
    from halfturn.actions import window_frames
    before, after = window_frames(cfg)
    pad = int(round(cfg["actions"]["pad_s"] * cfg["gsr"]["fps"]))
    return before + pad, after + pad


def build(cfg, run: str = RUN, skip: set[str] | None = None) -> nbf.NotebookNode:
    cands = {s: c for s, c in pack_candidates(cfg, skip).items() if c}
    before, after = frames_before_after(cfg)
    zips = {s: cfg["gsr"]["zips"][s] for s in cands}
    intro = f"""
# Half-Turn action classifier on Kaggle: 2D pose in the labelling windows ({run})

Private run for Project 4 (Half-Turn), classifier step C2 (docs/classifier-plan.md). It saves only small results
(keypoints, no frames):

1. Downloads the SoccerNet GSR splits it needs ({", ".join(zips.values())}) to `/tmp`, which is not saved.
2. Runs RTMPose-m (2D pose) on the player in each of the labelling pack's windows, {before} frames before the
   moment to {after} after: {", ".join(f"{s} {len(c)}" for s, c in cands.items())} windows. The windows come from
   the GSR labels on the laptop (`python -m halfturn.pack_actions`); no action label or guess is in this notebook.

**Settings**: Accelerator *GPU T4*, Internet *on*. Outputs go to `/kaggle/working/{run}/`. Keep this notebook
**private**.
"""
    return build_v11(cands, zips, before, after, intro=intro, out_name=run, zip_bytes=ZIP_BYTES)


def notebook_path(run: str):
    return NOTEBOOK if run == RUN else REPO_ROOT / "notebooks" / f"{run}_kaggle.ipynb"


def main(argv=None):
    import argparse
    from halfturn.actions import config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=RUN, help="output folder name on Kaggle and under kaggle_out")
    ap.add_argument("--skip-done", default=None, metavar="RUN", help="leave out windows already posed in this pulled run")
    a = ap.parse_args(argv)
    cfg = config()
    skip = posed_ids(cfg, a.skip_done) if a.skip_done else None
    nb = build(cfg, a.run, skip)
    nbf.validate(nb)
    path = notebook_path(a.run)
    nbf.write(nb, path)
    c = pack_candidates(cfg, skip)
    print(f"wrote {path.relative_to(REPO_ROOT)}: {len(nb.cells)} cells; window {frames_before_after(cfg)}; "
          + ", ".join(f"{s} {len(v)}" for s, v in c.items()) + (f" (skipped {len(skip)} already posed)" if skip else ""))


if __name__ == "__main__":
    main()
