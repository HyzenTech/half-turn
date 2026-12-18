"""Build notebooks/phase0_kaggle.ipynb from the repo's own modules.

    python -m halfturn.notebook

The notebook embeds halfturn/gsr.py, remote_zip.py and smoke.py as they stand, so Kaggle runs
the same code that was tested here (tests/test_notebook.py checks the copies match). Rebuild after
changing any of them. Saved without outputs.
"""
from __future__ import annotations

import nbformat as nbf

from halfturn.utils import REPO_ROOT

NOTEBOOK = REPO_ROOT / "notebooks" / "phase0_kaggle.ipynb"
EMBEDDED = ["__init__.py", "gsr.py", "remote_zip.py", "smoke.py"]

# Pinned downloads (checked on the laptop on 2026-12-18; sha256 of the files)
RTMPOSE_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
               "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth")
RTMPOSE_SHA256 = "e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2"
MOTIONBERT_URL = ("https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pose3d/"
                  "FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin")
MOTIONBERT_SHA256 = "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f"
MOTIONBERT_COMMIT = "705d3a95354db8bdb696b3492e47a3b5537174ff"
MMPOSE_TAG = "v1.3.2"
GSR_TEST_BYTES = 8845186210

# The pose environment: Python 3.10 with the last torch that has prebuilt mmcv 2.1.0 wheels
POSE_ENV = {
    "torch": "torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121",
    "mmcv": "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl",
    "rest": ("numpy==1.26.4 setuptools==69.5.1 mmengine==0.10.7 mmdet==3.2.0 json_tricks munkres "
             "xtcocotools==1.14.3 scipy==1.13.1 matplotlib==3.8.4 opencv-python==4.10.0.84 pillow"),
    "mmpose": "--no-deps mmpose==1.3.2",   # its chumpy dependency does not build; nothing here uses it
}


def _md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text):
    return nbf.v4.new_code_cell(text.strip())


def build() -> nbf.NotebookNode:
    cells = [_md(f"""
# Half-Turn, Phase 0 on Kaggle

Private run for Project 4 (Half-Turn). It does five things and saves only small results:

1. Measures this session's limits: disk, GPU, RAM (the weekly GPU quota is typed in by hand, see 1).
2. Downloads the SoccerNet GSR **test split only** (`test.zip`, 8.85 GB) to `/tmp`, which is not saved.
3. Builds the coverage table for the test split from its label files (a cross-check of the laptop's table).
4. Builds a Python 3.10 pose environment (torch 2.1.2 + CUDA 12.1, mmcv 2.1.0, MMPose 1.3.2) and
   fetches MotionBERT-Lite. The pinned versions were tested on the laptop (CPU) on 2026-12-18.
5. Smoke test: a 2D (RTMPose-m) and a 3D (MotionBERT-Lite) skeleton for one player.

**Settings before running**: Accelerator *GPU T4 x2* (P100 also works), Internet *on*.
Expected time: about 15 to 20 minutes. Outputs go to `/kaggle/working/phase0/` (well under 50 MB).
The 2D drawing shows a crop of a broadcast frame: keep this notebook **private** and never publish its output.
"""),
        _md("## 0. Paths"),
        _code("""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
OUT = Path("/kaggle/working/phase0") if ON_KAGGLE else Path("phase0_out")   # saved with the notebook version
WORK = Path("/tmp/halfturn")                                                 # not saved: zip, env, sources
CODE = WORK / "code"
for p in (OUT, WORK, CODE / "halfturn"):
    p.mkdir(parents=True, exist_ok=True)
T0 = time.time()

def run(cmd, log=None):
    \"\"\"Run a shell command, print its tail, stop on failure.\"\"\"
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
        _md("""
## 1. Session limits

Kaggle does not expose the weekly GPU quota to code. Before running, read it in the editor
(right panel, *Session options*, or your profile's *Settings*) and type it into `WEEKLY_GPU_QUOTA`.
"""),
        _code("""
WEEKLY_GPU_QUOTA = ""   # type what Kaggle shows, e.g. "30 h a week, 30 h left"

def disk(path):
    try:
        u = shutil.disk_usage(path)
        return {"total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1)}
    except FileNotFoundError:
        return None

mem = {l.split(":")[0]: l.split(":")[1].strip() for l in open("/proc/meminfo") if l.startswith(("MemTotal", "MemAvailable"))}
gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout.strip().splitlines()
try:
    import torch
    image_torch = torch.__version__
except Exception as e:
    image_torch = f"not importable: {e}"
env = {
    "python": sys.version.split()[0],
    "image_torch": image_torch,
    "cpus": os.cpu_count(),
    "memory": mem,
    "gpus": gpu,
    "disk": {p: disk(p) for p in ["/kaggle/working", "/kaggle/tmp", "/tmp", "/"]},
    "weekly_gpu_quota_typed": WEEKLY_GPU_QUOTA or "not filled in",
    "internet": subprocess.run("curl -sI -m 20 https://huggingface.co -o /dev/null -w '%{http_code}'",
                               shell=True, capture_output=True, text=True).stdout,
}
(OUT / "env.json").write_text(json.dumps(env, indent=1))
print(json.dumps(env, indent=1))
assert gpu, "No GPU: set Accelerator to GPU T4 x2 (or P100) in the notebook settings"
assert env["internet"].startswith(("2", "3")), "No internet: turn Internet on in the notebook settings"
"""),
        _md("## 2. The repo's code (embedded copies of `halfturn/`)"),
    ]
    for name in EMBEDDED:
        src = (REPO_ROOT / "halfturn" / name).read_text()
        cells.append(_code(f"%%writefile /tmp/halfturn/code/halfturn/{name}\n{src}"))
    cells += [
        _code("""
sys.path.insert(0, str(CODE))
from halfturn import gsr
print("halfturn code ready:", sorted(p.name for p in (CODE / "halfturn").glob("*.py")))
"""),
        _md("## 3. Download the GSR test split (test.zip only, not saved)"),
        _code(f"""
from huggingface_hub import hf_hub_download

free = shutil.disk_usage("/tmp").free / 1e9
print(f"free on /tmp: {{free:.1f}} GB")
assert free > 12, "Not enough temporary disk for the 8.85 GB test.zip"
t = time.time()
ZIP = Path(hf_hub_download(repo_id="SoccerNet/SN-GSR-2025", filename="test.zip", repo_type="dataset",
                           local_dir=str(WORK / "gsr")))
size = ZIP.stat().st_size
print(ZIP, f"{{size / 1e9:.2f}} GB in {{time.time() - t:.0f}} s")
assert size == {GSR_TEST_BYTES}, "test.zip size differs from the Hugging Face listing of 2026-12-18"
"""),
        _md("## 4. Coverage of the test split (label files only)"),
        _code("""
import csv, zipfile
z = zipfile.ZipFile(ZIP)
seq_info = json.loads(z.read("sequences_info.json"))
label_files = sorted(n for n in z.namelist() if n.endswith("Labels-GameState.json"))
clips = []
for name in label_files:
    s = gsr.clip_summary(json.loads(z.read(name)))
    s["split"] = "test"
    clips.append(s)
with open(OUT / "coverage_test_clips.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(clips[0]))
    w.writeheader()
    w.writerows(clips)
table = gsr.coverage_rows(clips)
(OUT / "coverage_test.json").write_text(json.dumps({"sequences_info": {k: len(v) for k, v in seq_info.items()
                                                    if isinstance(v, list)}, "table": table}, indent=1))
print("clips in sequences_info:", {k: len(v) for k, v in seq_info.items() if isinstance(v, list)})
for row in table:
    print(row)
"""),
        _md("""
## 5. Pose environment (Python 3.10, separate from Kaggle's own Python)

mmcv 2.1.0 has prebuilt wheels only up to torch 2.1 and Python 3.11, so the pose code runs in its own
environment built with `uv`. Install log: `phase0/install.log`.
"""),
        _code(f"""
PY = WORK / "poseenv" / "bin" / "python"
run("pip install -q uv", "install.log")
run(f"uv venv -q --python 3.10 {{WORK / 'poseenv'}}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['torch']}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['mmcv']} {POSE_ENV['rest']}", "install.log")
run(f"uv pip install -q --python {{PY}} {POSE_ENV['mmpose']}", "install.log")
versions = run(f'''{{PY}} -W ignore -c "import torch, mmcv, mmengine, mmpose, numpy; print(torch.__version__, mmcv.__version__, mmengine.__version__, mmpose.__version__, numpy.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"''')
(OUT / "pose_env.txt").write_text(versions)
assert "True" in versions, "torch in the pose environment does not see the GPU"
"""),
        _md("## 6. MMPose configs, MotionBERT code and both checkpoints (pinned, hash-checked)"),
        _code(f"""
import hashlib, urllib.request

def fetch(url, dest, sha256):
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    h = hashlib.sha256(dest.read_bytes()).hexdigest()
    assert h == sha256, f"{{dest.name}}: sha256 {{h}} is not the pinned {{sha256}}"
    print(dest.name, f"{{dest.stat().st_size / 1e6:.1f}} MB, sha256 ok")

if not (WORK / "mmpose").exists():
    run(f"git clone -q --depth 1 --branch {MMPOSE_TAG} https://github.com/open-mmlab/mmpose.git {{WORK / 'mmpose'}}")
if not (WORK / "MotionBERT").exists():
    run(f"git clone -q https://github.com/Walter0807/MotionBERT.git {{WORK / 'MotionBERT'}}")
    run(f"git -C {{WORK / 'MotionBERT'}} checkout -q {MOTIONBERT_COMMIT}")
(WORK / "ckpt").mkdir(exist_ok=True)
fetch("{RTMPOSE_URL}", WORK / "ckpt" / "rtmpose-m.pth", "{RTMPOSE_SHA256}")
fetch("{MOTIONBERT_URL}", WORK / "ckpt" / "motionbert_lite.bin", "{MOTIONBERT_SHA256}")
"""),
        _md("## 7. Smoke test: one player, 2 seconds, 2D and 3D"),
        _code("""
run(f"cd {CODE} && {PY} -W ignore -m halfturn.smoke --zip {ZIP} --mmpose-root {WORK / 'mmpose'} "
    f"--pose-ckpt {WORK / 'ckpt' / 'rtmpose-m.pth'} --motionbert-root {WORK / 'MotionBERT'} "
    f"--lifter-ckpt {WORK / 'ckpt' / 'motionbert_lite.bin'} --out {OUT / 'smoke'}", "smoke.log")
smoke = json.loads((OUT / "smoke" / "smoke.json").read_text())
print(json.dumps(smoke, indent=1))
from IPython.display import Image, display
display(Image(str(OUT / "smoke" / "skeleton_2d.png"), width=300), Image(str(OUT / "smoke" / "skeleton_3d.png"), width=380))
"""),
        _md("""
## 8. Summary

When this cell has run: *Save Version* (top right), *Save & Run All* if you ran it interactively,
then download the output folder `phase0/` from the version's *Output* tab and put it in
`~/workspace/data/half-turn/kaggle/phase0/` on the laptop.
"""),
        _code("""
files = {str(p.relative_to(OUT)): p.stat().st_size for p in sorted(OUT.rglob("*")) if p.is_file()}
summary = {"minutes": round((time.time() - T0) / 60, 1), "files": files,
           "out_mb": round(sum(files.values()) / 1e6, 2),
           "smoke_ok": (OUT / "smoke" / "skeleton_3d.png").exists()}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    return nb


def main():
    nb = build()
    nbf.validate(nb)
    NOTEBOOK.parent.mkdir(exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK.relative_to(REPO_ROOT)}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
