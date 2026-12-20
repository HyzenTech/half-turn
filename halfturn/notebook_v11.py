"""Build notebooks/v11_kaggle.ipynb: 2D pose with v1.1's longer window, on the test and validation splits.

    python -m halfturn.v11 notebook      # after `python -m halfturn.v11 find`

Like Phase 1's notebook (it embeds halfturn/pose2d.py unchanged and uses the same pinned pose
environment and RTMPose checkpoint), with three differences: the window runs 1.0 s after the in-reach
frame instead of 0.5 s; it covers the validation split (check 3b) as well as the test split (check 3's
receptions, to re-check the frozen reading moment); and it makes no review videos. Saved without outputs.
"""
from __future__ import annotations

import json

import nbformat as nbf

from halfturn.notebook import GSR_TEST_BYTES, MMPOSE_TAG, POSE_ENV, RTMPOSE_SHA256, RTMPOSE_URL, _code, _md
from halfturn.utils import REPO_ROOT

NOTEBOOK = REPO_ROOT / "notebooks" / "v11_kaggle.ipynb"
EMBEDDED = ["__init__.py", "pose2d.py"]
GSR_VALID_BYTES = 11169497921          # valid.zip on Hugging Face, from a HEAD request on 2026-12-19
ZIP_BYTES = {"test": GSR_TEST_BYTES, "validation": GSR_VALID_BYTES}


def build(candidates: dict[str, list[dict]], zips: dict[str, str], before: int, after: int,
          intro: str | None = None, out_name: str = "v11", zip_bytes: dict | None = None) -> nbf.NotebookNode:
    """The notebook; intro, out_name and zip_bytes let the classifier's run (halfturn.notebook_actions) reuse it."""
    n = {s: len(c) for s, c in candidates.items()}
    zip_bytes = zip_bytes or ZIP_BYTES
    cells = [_md(intro) if intro else _md(f"""
# Half-Turn v1.1 on Kaggle: 2D pose with the longer window

Private run for Project 4 (Half-Turn), v1.1 step 3.1b. It saves only small results (keypoints, no frames):

1. Downloads the SoccerNet GSR **test and validation splits** ({", ".join(zips[s] for s in candidates)}) to `/tmp`,
   which is not saved.
2. Runs RTMPose-m (2D pose) on the candidate player in every reception candidate's window, {before} frames
   before the in-reach frame to {after} after (v1.0 stopped at 12 after): {", ".join(f"{s} {k}" for s, k in n.items())}
   candidates. The candidates come from the GSR labels on the laptop (`python -m halfturn.v11 find`).

**Settings**: Accelerator *GPU T4*, Internet *on*. Outputs go to `/kaggle/working/v11/`. Keep this notebook
**private**.
"""),
        _md("## 0. Paths"),
        _code(f"""
import json, os, subprocess, sys, time
from pathlib import Path

OUT = Path("/kaggle/working/{out_name}") if Path("/kaggle/working").exists() else Path("{out_name}_out")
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
            f.write(f"$ {{cmd}}\\n{{text}}\\n")
    print("\\n".join(text.strip().splitlines()[-8:]))
    print(f"[{{time.time() - t:.0f}} s, exit {{r.returncode}}]")
    if r.returncode:
        raise RuntimeError(f"failed: {{cmd}}")
    return r.stdout
"""),
        _md("## 1. The repo's code and the candidate lists"),
    ]
    for name in EMBEDDED:
        src = (REPO_ROOT / "halfturn" / name).read_text()
        cells.append(_code(f"%%writefile /tmp/halfturn/code/halfturn/{name}\n{src}"))
    for split, cands in candidates.items():
        cells.append(_code(f"%%writefile /tmp/halfturn/candidates_{split}.json\n" + json.dumps(cands)))
    cells += [
        _md("## 2. Download the two splits (not saved)"),
        _code(f"""
from huggingface_hub import hf_hub_download
ZIPS = {{}}
for split, name, size in {[(s, zips[s], zip_bytes[s]) for s in candidates]!r}:
    t = time.time()
    ZIPS[split] = Path(hf_hub_download(repo_id="SoccerNet/SN-GSR-2025", filename=name, repo_type="dataset",
                                       local_dir=str(WORK / "gsr")))
    print(split, ZIPS[split], f"{{ZIPS[split].stat().st_size / 1e9:.2f}} GB in {{time.time() - t:.0f}} s")
    assert ZIPS[split].stat().st_size == size, f"{{name}} size differs from the Hugging Face listing"
"""),
        _md("## 3. Pose environment (as in Phase 0 and 1) and the pinned RTMPose-m checkpoint"),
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
        _md("## 4. 2D pose in every candidate's window, one split at a time"),
        _code(f"""
for split in ZIPS:
    run(f"cd {{CODE}} && {{PY}} -W ignore -m halfturn.pose2d --zip {{ZIPS[split]}} "
        f"--candidates {{WORK / ('candidates_' + split + '.json')}} --before {before} --after {after} "
        f"--mmpose-root {{WORK / 'mmpose'}} --pose-ckpt {{WORK / 'ckpt' / 'rtmpose-m.pth'}} "
        f"--out {{OUT / 'pose2d' / split}}", f"pose2d_{{split}}.log")
    rep = json.loads((OUT / "pose2d" / split / "pose2d.json").read_text())
    print(split, {{k: v for k, v in rep.items() if k != "clips"}})
"""),
        _md("## 5. Summary"),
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
