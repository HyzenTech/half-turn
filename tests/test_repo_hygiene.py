"""Nothing private, raw or video may be tracked by git (plan ground rules)."""
from __future__ import annotations

import subprocess

from halfturn.utils import REPO_ROOT

MUST_IGNORE = ["private/HANDOFF.md", "private/PLAN.md", "build/x.html", "data/x.json", "x.parquet",
               "x.duckdb", "x.zip", "frame.jpg", "clip.mp4", "w.pth", "w.bin", "kaggle_out/a.npy",
               "x.npy", ".venv/bin/python", "remy.fbx", "pitch.blend", "synthetic/a.png"]


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def test_private_data_video_and_weights_are_ignored():
    for path in MUST_IGNORE:
        assert _git("check-ignore", "-q", path).returncode == 0, f"{path} is not git-ignored"


def test_no_private_data_or_video_file_is_tracked():
    tracked = _git("ls-files").stdout.split()
    bad = [p for p in tracked if p.startswith(("private/", "build/", "data/")) or
           p.endswith((".zip", ".jpg", ".jpeg", ".mp4", ".mkv", ".npy", ".pth", ".bin", ".duckdb", ".fbx", ".blend"))]
    assert not bad, bad


def test_notebook_is_saved_without_outputs():
    import nbformat
    nb = nbformat.read(REPO_ROOT / "notebooks" / "phase0_kaggle.ipynb", as_version=4)
    assert all(not c.get("outputs") and not c.get("execution_count") for c in nb.cells if c.cell_type == "code")
