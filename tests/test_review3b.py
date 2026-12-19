"""Check 3b: blind pack data, mark checking, the pre-registered scoring walk and pass line."""
import json

import numpy as np
import pandas as pd
import pytest

from halfturn.pack3b import PAGE_ITEM_KEYS, clip_bounds, review_order
from halfturn.review3b import PAGE, clean_mark, is_done, scored_rows, verdict
from halfturn.utils import load_config

R3B = load_config()["review3b"]


def test_review3b_is_pre_registered_as_the_plan_says():
    assert R3B["split"] == "validation" and R3B["receptions"] == 120
    assert R3B["within_deg"] == 45 and R3B["pass_share"] == 0.75


def test_clip_bounds_are_jittered_within_the_rule_and_repeatable():
    starts, ends = [], []
    for pos in range(200):
        f0, f1 = clip_bounds(400, pos, R3B, 25)
        starts.append(400 - f0); ends.append(f1 - 400)
        assert (f0, f1) == clip_bounds(400, pos, R3B, 25)
    assert min(starts) >= round(1.3 * 25) and max(starts) <= round(2.0 * 25)
    assert min(ends) >= round(1.0 * 25) and max(ends) <= round(1.4 * 25)
    assert len(set(starts)) > 5                                  # the tool's moment is not at a fixed point
    assert clip_bounds(10, 0, R3B, 25)[0] == 1 and clip_bounds(745, 0, R3B, 25)[1] == 750


def test_review_order_is_a_seeded_permutation():
    df = pd.DataFrame({"candidate_id": [f"c{i}" for i in range(50)]})
    a, b = review_order(df, 5), review_order(df, 5)
    assert a.candidate_id.tolist() == b.candidate_id.tolist() and sorted(a.candidate_id) == sorted(df.candidate_id)
    assert a.candidate_id.tolist() != df.candidate_id.tolist()


def test_clean_mark_keeps_only_valid_fields():
    m = clean_mark({"reception": "yes", "touch": 12, "arrow": 3, "cant_tell": False, "facing_vp": 1, "shape": "open"}, 60)
    assert {k: m[k] for k in ("reception", "touch", "arrow", "cant_tell")} == {"reception": "yes", "touch": 12, "arrow": 3,
                                                                              "cant_tell": False}
    assert "facing_vp" not in m and "shape" not in m
    bad = clean_mark({"reception": "maybe", "touch": 99, "arrow": 9}, 60)
    assert bad["reception"] is None and bad["touch"] is None and bad["arrow"] is None


def test_is_done():
    assert is_done({"reception": "no"}) and is_done({"reception": "yes", "cant_tell": True})
    assert is_done({"reception": "yes", "arrow": 0, "touch": 5})
    assert not is_done({"reception": "yes", "arrow": 0}) and not is_done({"reception": "yes", "touch": 5})
    assert not is_done(None) and not is_done({"reception": None, "arrow": 2, "touch": 3})


def _shape(f, goal=0.0):
    return {"facing_vp": f, "facing_mb": f, "facing_2d": f + 90, "shape_vp": "open", "shape_mb": "open", "shape_2d": "half",
            "goal_dir_deg": goal, "read_frame": 108, "turning": False}


def test_scoring_walks_in_order_stops_at_n_and_refuses_gaps():
    key = [{"id": f"B{i:03d}", "candidate_id": f"c{i}", "frame": 100, "f0": 60} for i in range(1, 7)]
    marks = {"B001": {"reception": "no"},
             "B002": {"reception": "yes", "arrow": 0, "touch": 48},          # frame 60 + 48 - 1 = 107
             "B003": {"reception": "yes", "cant_tell": True},
             "B004": {"reception": "yes", "arrow": 4, "touch": 50},
             "B005": {"reception": "yes", "arrow": 2, "touch": 45}}          # B006 unmarked, after the 2nd reception
    shapes = {f"c{i}": _shape(10.0) for i in range(1, 7)}
    rows, counts = scored_rows(key, marks, shapes, 2)
    assert [r["id"] for r in rows] == ["B002", "B004"]
    assert counts == {"walked": 4, "not_reception": 1, "cant_tell": 1}
    assert rows[0]["his_touch_frame"] == 107 and rows[0]["err_vp"] == 10 and rows[1]["err_vp"] == 170
    assert rows[0]["his_shape"] == "open" and rows[1]["his_shape"] == "closed"   # from his arrow and the goal line
    with pytest.raises(ValueError):
        scored_rows(key, marks, shapes, 4)                                    # B006 unmarked before the 4th


def test_verdict_needs_75_percent_and_more_than_2d():
    mk = lambda vp, d2: pd.DataFrame({"err_vp": vp, "err_mb": vp, "err_2d": d2})
    assert verdict(mk([10] * 75 + [90] * 25, [90] * 100), 45, 0.75)[0]
    assert not verdict(mk([10] * 74 + [90] * 26, [90] * 100), 45, 0.75)[0]
    assert not verdict(mk([10] * 80 + [90] * 20, [10] * 80 + [90] * 20), 45, 0.75)[0]     # ties 2D: not more


def test_page_and_pack_carry_no_model_output_or_tool_moment():
    page = PAGE.read_text()
    for word in ("facing_", "touch_s", "read_frame", "in_reach", "turning", "candidate", "shape_", "to_goal"):
        assert word not in page
    out = load_config()["paths"]["data"] / "review3b"
    if not (out / "pack.json").exists():
        return
    pack = json.loads((out / "pack.json").read_text())
    assert set(pack) == {"items", "receptions", "eligible"}
    for f in sorted((out / "items").glob("B*.json"))[:50]:
        it = json.loads(f.read_text())
        assert set(it) == PAGE_ITEM_KEYS
        codes = {p[2] for fr in it["minimap"] for p in fr}
        assert codes <= {"me", "b", "r", "L", "R", "gL", "gR", "?"}
        assert len(it["minimap"]) == it["n_frames"]
