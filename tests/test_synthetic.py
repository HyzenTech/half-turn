import numpy as np

from halfturn.synthetic import make_specs
from halfturn.utils import REPO_ROOT, load_config


def test_specs_are_fixed_by_the_seed_and_within_the_config():
    cfg = load_config()
    s = cfg["synthetic"]
    a, b = make_specs(cfg), make_specs(cfg)
    assert a == b and len(a) == s["clips"]
    names = [p["animation"] for spec in a for p in spec["players"]]
    for anim in s["animations"]:        # every move is used, and evenly
        assert abs(names.count(anim) - len(names) / len(s["animations"])) <= 1
    for spec in a:
        chars = [p["character"] for p in spec["players"]]
        assert len(chars) == s["players_per_clip"] == len(set(chars))
        pos = np.array([[p["x"], p["y"]] for p in spec["players"]])
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(len(pos)) * 99
        assert d.min() >= s["spacing_m"][0]
        assert np.all(np.abs(pos[:, 0]) < 52.5) and np.all(np.abs(pos[:, 1]) < 34)
        x, y, z = spec["camera"]["position"]
        assert y < -34 and s["camera"]["height_m"][0] <= z <= s["camera"]["height_m"][1]
        assert s["box_height_px"][0] <= spec["target_box_height_px"] <= s["box_height_px"][1]


def test_blender_script_and_outputs_stay_out_of_git():
    script = (REPO_ROOT / "blender" / "build_synthetic.py").read_text()
    assert "never training" in script
    assert str(load_config()["paths"]["synthetic"]).startswith(str(REPO_ROOT)) is False
