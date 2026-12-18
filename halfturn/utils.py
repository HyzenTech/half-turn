"""Config loading."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def load_config(name: str = "base") -> dict:
    """configs/<name>.yaml; entries under 'paths' come back as Path ('~' expanded, relative to the repo root)."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg.get("paths", {}).items():
        p = Path(value).expanduser()
        cfg["paths"][key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg
