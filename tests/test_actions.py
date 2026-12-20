"""Action classifier C1: the label-only candidate finder and the labelling pack's rules."""
import numpy as np
import pandas as pd

from halfturn.actions import attacked_goal_x, dedupe, find_clip, path_crossing_y, runs_of
from halfturn.utils import load_config

CFG = load_config()


def test_actions_config_is_as_planned():
    a = CFG["actions"]
    assert a["classes"] == ["pass", "shot", "challenge", "run"] and a["splits"] == ["train", "validation", "test"]
    assert a["window_s"] == {"before": 1.0, "after": 0.6}
    assert a["pack"]["quota"] == {"shot": "all", "pass": 115, "challenge": 115, "run": 115}
    assert "halfturn_actions" in a["duckdb"]


def test_runs_of_and_bridging():
    m = np.array([0, 1, 1, 1, 0, 1, 1, 0, 0, 1], bool)
    assert runs_of(m, 2) == [(1, 3), (5, 6)]
    assert runs_of(m, 3, bridge=1) == [(1, 6)]
    assert runs_of(np.zeros(5, bool), 1) == []


def test_path_crossing_and_goal_side():
    assert path_crossing_y((40, 0), (45, 1), 52.5) == 2.5
    assert path_crossing_y((40, 0), (35, 1), 52.5) is None            # moving away from that goal
    assert attacked_goal_x("left") == 52.5 and attacked_goal_x("right") == -52.5 and attacked_goal_x(None) is None


def test_dedupe_keeps_priority_per_player():
    c = pd.DataFrame({"moment": [100, 105, 300, 110], "track_id": [1, 1, 1, 2],
                      "guess": ["pass", "shot", "run", "run"], "ball_speed_mps": [np.nan] * 4})
    d = dedupe(c, 20)
    assert sorted(zip(d.track_id, d.guess)) == [(1, "run"), (1, "shot"), (2, "run")]


def _scene(n=200):
    """Two teams on a toy pitch: player 1 (left) holds the ball then kicks it at the right goal; player 2 (right) runs."""
    rows = []
    for f in range(1, n + 1):
        # player 1 stands at (30, 0); the ball sits at his feet until frame 80, then flies toward (52.5, 1) at 20 m/s
        bx = 30.0 if f <= 80 else min(30.0 + 0.8 * (f - 80), 60.0)
        by = 0.0 if f <= 80 else min(0.04 * (f - 80), 2.0)
        rows.append(dict(frame=f, track_id=99, category="ball", role="ball", team=None, jersey=None, box_x=900.0,
                         box_y=500.0, box_w=10.0, box_h=10.0, pitch_x=bx, pitch_y=by))
        rows.append(dict(frame=f, track_id=1, category="player", role="player", team="left", jersey="9", box_x=880.0,
                         box_y=420.0, box_w=40.0, box_h=100.0, pitch_x=30.0, pitch_y=0.0))
        # player 2 runs along the far side at 6 m/s, far from the ball
        rows.append(dict(frame=f, track_id=2, category="player", role="player", team="right", jersey="4", box_x=100.0,
                         box_y=100.0, box_w=30.0, box_h=80.0, pitch_x=-40.0 + 6.0 * f / 25, pitch_y=30.0))
    return pd.DataFrame(rows)


def test_find_clip_on_a_toy_scene():
    pos = _scene()
    # the ball box must follow the pitch path for the reach test: keep it at player 1's feet only while held
    pos.loc[(pos.category == "ball") & (pos.frame > 80), ["box_x", "box_y"]] = [1500.0, 200.0]
    c = find_clip(pos, CFG, n_frames=200)
    shot = c[c.guess == "shot"]
    assert len(shot) == 1 and int(shot.track_id.iloc[0]) == 1 and abs(int(shot.moment.iloc[0]) - 80) <= 1
    run = c[c.guess == "run"]
    assert set(run.track_id) == {2}
    assert not (c.guess == "challenge").any()
    before, after = 25, 15
    assert (c.moment - before >= 1).all() and (c.moment + after <= 200).all()
    assert set(c.team) <= {"left", "right"}


# ---------- the labelling pack ----------
import json

from halfturn.actions import config as actions_config
from halfturn.label_actions import PAGE, clean_label
from halfturn.pack_actions import PAGE_ITEM_KEYS, bounds, round_robin, select


def _cands():
    rows = []
    for g in (2, 3, 4):
        for k in range(30):
            rows.append({"candidate_id": f"SNGS-{g}{k:02d}-100-{k}", "game_id": g,
                         "guess": ["pass", "run", "challenge", "shot", "pass", "run"][k % 6]})
    return pd.DataFrame(rows)


def test_round_robin_alternates_matches_and_is_seeded():
    c = _cands()
    rr = round_robin(c, 6)
    assert rr.game_id.tolist()[:6] == [2, 3, 4, 2, 3, 4]
    assert rr.candidate_id.tolist() == round_robin(c, 6).candidate_id.tolist()
    assert sorted(rr.candidate_id) == sorted(c.candidate_id)


def test_select_takes_all_shots_and_quota_of_the_rest_shuffled():
    c = _cands()
    s = select(c, {"shot": "all", "pass": 7, "challenge": 4, "run": 5}, 6)
    assert s.guess.value_counts().to_dict() == {"shot": 15, "pass": 7, "run": 5, "challenge": 4}
    assert s.candidate_id.tolist() == select(c, {"shot": "all", "pass": 7, "challenge": 4, "run": 5}, 6).candidate_id.tolist()
    assert s.guess.tolist() != sorted(s.guess.tolist())                       # classes mixed
    more = select(c, {"shot": "all", "pass": 7, "challenge": 4, "run": 5}, 6, {"run": 3})
    assert set(s.candidate_id) < set(more.candidate_id) and (more.guess == "run").sum() == 8


def test_bounds_window_and_pad():
    cfg = actions_config()
    assert bounds(100, cfg) == (63, 127, 75, 115)            # window 25 before, 15 after; 12 frames of pad each side
    assert bounds(30, cfg)[0] == 1 and bounds(740, cfg, 750)[1] == 750


def test_clean_label():
    assert clean_label({"label": "shot", "guess": "pass"})["label"] == "shot"
    assert set(clean_label({"label": "shot"})) == {"label", "at"}
    assert clean_label({"label": "dribble"})["label"] is None


def test_labelling_page_and_items_carry_no_finder_guess():
    page = PAGE.read_text()
    for word in ("guess", "candidate", "action_class", "SNGS", "moment"):
        assert word not in page
    out = load_config()["paths"]["data"] / "actions_pack"
    if not (out / "pack.json").exists():
        return
    assert set(json.loads((out / "pack.json").read_text())) == {"items", "labels"}
    for f in sorted((out / "items").glob("A*.json"))[:50]:
        it = json.loads(f.read_text())
        assert set(it) == PAGE_ITEM_KEYS and len(it["minimap"]) == it["n_frames"]
        assert 1 <= it["window"][0] < it["window"][1] <= it["n_frames"]


def test_a_close_shot_saved_at_once_is_still_found():
    pos = _scene()
    pos.loc[(pos.category == "ball") & (pos.frame > 80), ["box_x", "box_y"]] = [1500.0, 200.0]
    # a right-team keeper 5 m out: the ball comes into his reach 3 frames after it leaves the kicker (under the 4 a pass needs)
    keep = pos[pos.track_id == 2].copy()
    keep[["track_id", "category", "role", "pitch_x", "pitch_y", "box_x", "box_y"]] = [3, "goalkeeper", "goalkeeper", 35.0, 1.0, 1700.0, 300.0]
    c = find_clip(pd.concat([pos, keep]), CFG, n_frames=200)
    assert (c[c.track_id == 1].guess == "shot").sum() == 1


def test_shot_by_clip_time_only_moves_pass_guesses_in_the_span():
    from halfturn.actions import shot_by_clip_time
    c = pd.DataFrame({"moment": [300, 375, 400, 600], "guess": ["pass", "pass", "challenge", "shot"]})
    d = shot_by_clip_time(c, [13, 19], 25)
    assert d.guess.tolist() == ["pass", "shot", "challenge", "shot"]
    assert d.why.tolist() == ["", "clip_time", "", "path"]
    assert shot_by_clip_time(c, None, 25).guess.tolist() == c.guess.tolist()


def test_actions_notebook_embeds_pose2d_and_carries_no_labels():
    import nbformat
    from halfturn.notebook_actions import NOTEBOOK
    from halfturn.utils import REPO_ROOT
    if not NOTEBOOK.exists():
        return
    nb = nbformat.read(NOTEBOOK, 4)
    header = "%%writefile /tmp/halfturn/code/halfturn/pose2d.py\n"
    cell = next(c.source for c in nb.cells if c.source.startswith(header))
    assert cell[len(header):] == (REPO_ROOT / "halfturn" / "pose2d.py").read_text().strip(), \
        "run: python -m halfturn.notebook_actions"
    for c in nb.cells:
        if c.source.startswith("%%writefile /tmp/halfturn/candidates_"):
            for row in json.loads(c.source.split("\n", 1)[1]):
                assert set(row) == {"candidate_id", "clip", "frame", "track_id"}
    src = "\n".join(c.source for c in nb.cells          # the notebook's own cells and the candidate lists
                    if c.cell_type == "code" and not c.source.startswith("%%writefile /tmp/halfturn/code/"))
    for word in ("guess", '"shot"', '"challenge"', '"run"', "label"):
        assert word not in src
    assert "train.zip" in src and "valid.zip" in src and "test.zip" in src


def test_freeze_labels_needs_every_item_and_hashes():
    import pytest
    from halfturn.label_actions import freeze_labels
    lab = {"A001": {"label": "pass"}, "A002": {"label": "other"}}
    rec = freeze_labels(lab, ["A001", "A002"], "n")
    assert rec["labels"] == {"A001": "pass", "A002": "other"} and rec["counts"] == {"other": 1, "pass": 1}
    assert len(rec["sha256"]) == 64
    with pytest.raises(SystemExit):
        freeze_labels(lab, ["A001", "A002", "A003"])


def test_fill_time_interpolates_and_edges():
    import numpy as np
    from halfturn.train_actions import fill_time
    a = np.array([[np.nan, np.nan], [1.0, np.nan], [np.nan, np.nan], [3.0, np.nan]])
    f = fill_time(a)
    assert f[:, 0].tolist() == [1.0, 1.0, 2.0, 3.0] and f[:, 1].tolist() == [0.0] * 4


def test_features_2d_pelvis_relative_and_scaled():
    import numpy as np
    from halfturn.train_actions import features_2d
    xy = np.zeros((3, 17, 2)); xy[:, 11] = [100, 200]; xy[:, 12] = [110, 200]; xy[:, 0] = [105, 100]
    xy[1, 5] = np.nan
    sc = np.full((3, 17), 0.9)
    f = features_2d(xy, sc, np.full(3, 50.0)).reshape(3, 17, 3)
    assert np.allclose(f[:, 0, :2], [0.1 * 0 + 0.0, -2.0])      # nose 100 px above pelvis, box 50 px
    assert f[1, 5, 2] == 0.0 and f[0, 5, 2] == 0.9 and np.isfinite(f).all()


def test_macro_f1_and_majority():
    import numpy as np
    from halfturn.actions_model import macro_f1
    y = np.array([0, 0, 1, 2, 3]); p = np.zeros(5, int)
    f, per = macro_f1(y, p)
    assert abs(per[0] - 2 * 2 / (2 * 2 + 3)) < 1e-9 and per[1:] == [0.0, 0.0, 0.0] and abs(f - per[0] / 4) < 1e-9


def test_judge_and_paired_bootstrap():
    import numpy as np
    from halfturn.train_actions import judge, paired_bootstrap
    assert judge(0.6, 0.5, 0.01, 0.13)["pass"]
    assert not judge(0.6, 0.5, -0.01, 0.13)["pass"]
    assert not judge(0.5, 0.6, 0.01, 0.13)["pass"]
    assert not judge(0.27, 0.2, 0.01, 0.13)["pass"]
    y = np.array([0, 1, 2, 3] * 3); clips = np.repeat(["a", "b", "c"], 4)
    fa, fb = paired_bootstrap(y, clips, [y], [np.zeros(12, int)], 50, 7)
    assert (fa == 1.0).all() and (fb < 1).all()
