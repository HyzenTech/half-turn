"""Build notebooks/phase1_kaggle.ipynb: 2D pose in every candidate's window, and the review videos.

    python -m halfturn.notebook_phase1      # after `python -m halfturn.receptions find`

Embeds halfturn/pose2d.py as it stands (tests/test_notebook.py checks the copy), the candidate list
from the DuckDB table candidates, and the review clip list. Uses Phase 0's pinned pose environment
and RTMPose checkpoint. Saved without outputs.
"""
from __future__ import annotations

import json

import nbformat as nbf

from halfturn.notebook import GSR_TEST_BYTES, MMPOSE_TAG, POSE_ENV, RTMPOSE_SHA256, RTMPOSE_URL, _code, _md
from halfturn.utils import REPO_ROOT, load_config

NOTEBOOK = REPO_ROOT / "notebooks" / "phase1_kaggle.ipynb"
EMBEDDED = ["__init__.py", "pose2d.py"]


def build(candidates: list[dict], review: list[str], before: int, after: int) -> nbf.NotebookNode:
    cells = [_md(f"""
# Half-Turn, Phase 1 on Kaggle

Private run for Project 4 (Half-Turn). It saves only small results:

1. Downloads the SoccerNet GSR **test split only** (`test.zip`) to `/tmp`, which is not saved.
2. Runs RTMPose-m (2D pose) on the candidate player in every reception candidate's window:
   {len(candidates)} candidates in {len({c['clip'] for c in candidates})} clips, {before} frames before
   the first touch to {after} after. The candidates come from the GSR labels on the laptop
   (`python -m halfturn.receptions find`).
3. Makes a small review video (960x540, H.264) of each of the {len(review)} clips Hafiz reviews
   for check 4.

**Settings**: Accelerator *GPU T4*, Internet *on*. Outputs go to `/kaggle/working/phase1/`.
The review videos and any drawing show broadcast frames: keep this notebook **private** and never
publish its output.
"""),
        _md("## 0. Paths"),
        _code("""
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

OUT = Path("/kaggle/working/phase1") if Path("/kaggle/working").exists() else Path("phase1_out")
WORK = Path("/tmp/halfturn")
CODE = WORK / "code"
for p in (OUT, WORK, CODE / "halfturn"):
    p.mkdir(parents=True, exist_ok=True)
T0 = time.time()

def run(cmd, log=None):
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    text = r.stdout + r.stderr
    if log:
        with open(OUT / log, "a") as f:
            f.write(f"$ {cmd}\\n{text}\\n")
    print("\\n".join(text.strip().splitlines()[-8:]))
    print(f"[{time.time() - t:.0f} s, exit {r.returncode}]")
    if r.returncode:
        raise RuntimeError(f"failed: {cmd}")
    return r.stdout
"""),
        _md("## 1. The repo's code and the candidate list"),
    ]
    for name in EMBEDDED:
        src = (REPO_ROOT / "halfturn" / name).read_text()
        cells.append(_code(f"%%writefile /tmp/halfturn/code/halfturn/{name}\n{src}"))
    cells += [
        _code("%%writefile /tmp/halfturn/candidates.json\n" + json.dumps(candidates)),
        _code("%%writefile /tmp/halfturn/review_clips.json\n" + json.dumps(review)),
        _md("## 2. Download the GSR test split (test.zip only, not saved)"),
        _code(f"""
from huggingface_hub import hf_hub_download
t = time.time()
ZIP = Path(hf_hub_download(repo_id="SoccerNet/SN-GSR-2025", filename="test.zip", repo_type="dataset",
                           local_dir=str(WORK / "gsr")))
print(ZIP, f"{{ZIP.stat().st_size / 1e9:.2f}} GB in {{time.time() - t:.0f}} s")
assert ZIP.stat().st_size == {GSR_TEST_BYTES}, "test.zip size differs from the Hugging Face listing of 2026-12-18"
"""),
        _md("## 3. Pose environment (as in Phase 0) and the pinned RTMPose-m checkpoint"),
        _code(f"""
import hashlib, urllib.request
PY = WORK / "poseenv" / "bin" / "python"
run("pip install -q uv", "install.log")
run(f"uv venv -q --python 3.10 {{WORK / 'poseenv'}}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['torch']}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['mmcv']} {POSE_ENV['rest']}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['mmpose']}", "install.log")
print(run(f'{{PY}} -W ignore -c "import torch, mmpose; print(torch.__version__, mmpose.__version__, torch.cuda.is_available())"'))
if not (WORK / "mmpose").exists():
    run(f"git clone -q --depth 1 --branch {MMPOSE_TAG} https://github.com/open-mmlab/mmpose.git {{WORK / 'mmpose'}}")
(WORK / "ckpt").mkdir(exist_ok=True)
ck = WORK / "ckpt" / "rtmpose-m.pth"
if not ck.exists():
    urllib.request.urlretrieve("{RTMPOSE_URL}", ck)
assert hashlib.sha256(ck.read_bytes()).hexdigest() == "{RTMPOSE_SHA256}", "RTMPose checkpoint hash differs"
"""),
        _md("## 4. 2D pose in every candidate's window"),
        _code(f"""
run(f"cd {{CODE}} && {{PY}} -W ignore -m halfturn.pose2d --zip {{ZIP}} --candidates {{WORK / 'candidates.json'}} "
    f"--before {before} --after {after} --mmpose-root {{WORK / 'mmpose'}} --pose-ckpt {{WORK / 'ckpt' / 'rtmpose-m.pth'}} "
    f"--out {{OUT / 'pose2d'}}", "pose2d.log")
rep = json.loads((OUT / "pose2d" / "pose2d.json").read_text())
print({{k: v for k, v in rep.items() if k != "clips"}})
"""),
        _md("## 5. Review videos for check 4 (private: broadcast frames)"),
        _code("""
review = json.loads((WORK / "review_clips.json").read_text())
z = zipfile.ZipFile(ZIP)
(OUT / "review").mkdir(exist_ok=True)
for clip in review:
    tmp = WORK / "frames" / clip
    names = sorted(n for n in z.namelist() if n.startswith(f"{clip}/img1/") and n.endswith(".jpg"))
    for n in names:
        z.extract(n, WORK / "frames")
    run(f"ffmpeg -y -loglevel error -framerate 25 -i {WORK / 'frames' / clip / 'img1'}/%06d.jpg "
        f"-vf scale=960:540 -c:v libx264 -preset veryfast -crf 27 -pix_fmt yuv420p -movflags +faststart "
        f"{OUT / 'review' / (clip + '.mp4')}", "review.log")
    shutil.rmtree(WORK / "frames" / clip)
    print(clip, len(names), "frames ->", round((OUT / "review" / (clip + ".mp4")).stat().st_size / 1e6, 1), "MB")
"""),
        _md("## 6. Summary"),
        _code("""
files = {str(p.relative_to(OUT)): p.stat().st_size for p in sorted(OUT.rglob("*")) if p.is_file()}
summary = {"minutes": round((time.time() - T0) / 60, 1), "files": len(files),
           "out_mb": round(sum(files.values()) / 1e6, 1)}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(summary)
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    return nb


def main():
    from halfturn.db import connect
    from halfturn.receptions import review_clips
    cfg = load_config()
    con = connect(cfg, read_only=True)
    cands = con.execute("SELECT candidate_id, clip, frame, track_id FROM candidates ORDER BY clip, frame").df()
    con.close()
    fps = cfg["gsr"]["fps"]
    before, after = round(cfg["window_s"]["before"] * fps), round(cfg["window_s"]["after"] * fps)
    nb = build([{k: (int(v) if k in ("frame", "track_id") else v) for k, v in r.items()}
                for r in cands.to_dict("records")], review_clips(cfg), before, after)
    nbf.validate(nb)
    nbf.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK.relative_to(REPO_ROOT)}: {len(nb.cells)} cells, {len(cands)} candidates")


if __name__ == "__main__":
    main()
