"""Check 3 scoring: which marks count, errors against Hafiz's arrow, McNemar."""
import json

from halfturn.review3 import ARROWS, check3_rows, mcnemar_p
from halfturn.utils import load_config


def test_check3_rows_keep_only_rated_receptions():
    key = [{"id": "R001", "candidate_id": "a", "confirmed": True},
           {"id": "R002", "candidate_id": "b", "confirmed": False},
           {"id": "R003", "candidate_id": "c", "confirmed": False},
           {"id": "R004", "candidate_id": "d", "confirmed": True},
           {"id": "R005", "candidate_id": "e", "confirmed": True}]
    marks = {"R001": {"arrow": 2, "shape": "half"},                       # 90 deg
             "R002": {"reception": "no", "arrow": 0},                     # not a reception: out
             "R003": {"reception": "yes", "arrow": 4, "shape": "closed"},
             "R004": {"cant_tell": True, "arrow": 0}}                     # can't tell: out; R005 unmarked: out
    s = lambda f: {"facing_vp": f, "facing_mb": f + 10, "facing_2d": f + 100, "shape_vp": "half", "shape_mb": "half", "shape_2d": "open"}
    shapes = {"a": s(80.0), "b": s(0.0), "c": s(-170.0), "d": s(0.0), "e": s(0.0)}
    rows = check3_rows(key, marks, shapes)
    assert [r["id"] for r in rows] == ["R001", "R003"]
    assert rows[0]["err_vp"] == 10 and rows[0]["err_2d"] == 90
    assert abs(rows[1]["err_vp"] - 10) < 1e-9          # -170 vs 180 wraps to 10
    assert ARROWS[2] == 90 and ARROWS[6] == -90


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert abs(mcnemar_p(10, 0) - 2 / 1024) < 1e-12
    assert mcnemar_p(5, 5) == 1.0


def test_pack_page_data_has_no_model_output():
    """The page sees pack.json only; it must carry no facing, angle or shape from the tool."""
    p = load_config()["paths"]["data"] / "review3" / "pack.json"
    if not p.exists():
        return
    text = p.read_text()
    for word in ("facing", "to_goal", "shape", "candidate_id", "vp", "mb", "2d"):
        assert f'"{word}' not in text
    pack = json.loads(text)
    assert all(set(it) == {"id", "confirmed", "touch_s", "minimap", "attacks"} for it in pack["check3"])
