import numpy as np
import pandas as pd

from halfturn.receptions import fill_gaps, find_clip, segments
from halfturn.utils import load_config


def scene(ball_xy, players):
    """positions rows: players = {track: (team, [(x, y)] per frame)}; boxes stand on the pitch point."""
    rows = []
    n = len(ball_xy)
    for f in range(n):
        bx, by = ball_xy[f]
        if not np.isnan(bx):
            # image: 20 px per metre, camera looking along -y; ball drawn at its ground point
            rows.append(("C", f + 1, 99, "ball", "ball", None, None, 500 + 20 * bx - 5, 600 - 5 * by - 5, 10, 10, bx, by))
        for t, (team, xy) in players.items():
            x, y = xy[f]
            rows.append(("C", f + 1, t, "player", "player", team, str(t), 500 + 20 * x - 20, 600 - 5 * y - 100,
                         40, 100, x, y))
    cols = ["clip", "frame", "track_id", "category", "role", "team", "jersey",
            "box_x", "box_y", "box_w", "box_h", "pitch_x", "pitch_y"]
    return pd.DataFrame(rows, columns=cols)


def test_a_pass_gives_one_reception_for_the_receiver():
    cfg = load_config()
    n = 100
    A, B = (0.0, 0.0), (20.0, 0.0)
    ball = np.zeros((n, 2))
    ball[:30] = A
    ball[30:55] = np.column_stack([np.linspace(1, 19, 25), np.zeros(25)])   # 18 m in 1 s: 18 m/s
    ball[55:] = B
    df = find_clip(scene(ball, {1: ("left", [A] * n), 2: ("left", [B] * n)}), cfg, n)
    assert list(df.track_id) == [2] and df.kind.iloc[0] == "pass_or_loose"
    assert abs(df.frame.iloc[0] - 56) <= 2 and df.ball_speed_mps.iloc[0] > 10


def test_a_dribble_touch_is_not_a_reception():
    cfg = load_config()
    n = 100
    xs = np.linspace(0, 20, n)
    player = [(x, 0.0) for x in xs]
    ball = np.array([(x + (2.5 if 40 <= i < 50 else 0.3), 0.0) for i, x in enumerate(xs)])  # pushed 2.5 m ahead
    df = find_clip(scene(ball, {1: ("left", player), 2: ("right", [(-30.0, 10.0)] * n)}), cfg, n)
    assert df.empty or not (df.kind == "pass_or_loose").any()


def test_gap_filling_and_segments():
    a = np.array([[0.0, 0], [np.nan, np.nan], [np.nan, np.nan], [3, 3], [np.nan, np.nan]])
    f = fill_gaps(a, 2)
    assert np.allclose(f[1], [1, 1]) and np.allclose(f[2], [2, 2]) and np.isnan(f[4, 0])
    assert np.isnan(fill_gaps(a, 1)[1, 0])
    hold = [(1, 0.5), (1, 0.5), None, (1, 0.5), None, None, (2, 1.0)]
    assert segments(hold) == [(1, 0, 3), (2, 6, 6)]


def test_pose_windows_skip_frames_without_a_box_and_share_decodes():
    from halfturn.pose2d import frame_jobs
    boxes = {(f, 7): (0, 0, 10, 20) for f in range(1, 101)}
    boxes.update({(f, 8): (5, 5, 15, 25) for f in range(1, 101) if f != 50})
    cands = [{"candidate_id": "a", "frame": 40, "track_id": 7}, {"candidate_id": "b", "frame": 55, "track_id": 8},
             {"candidate_id": "c", "frame": 3, "track_id": 7}]
    jobs, missing = frame_jobs(cands, boxes, before=10, after=5, n_frames=100)
    assert missing == 1                                   # frame 50 of b
    assert [c for c, _ in jobs[45]] == ["a", "b"]         # one decode for both
    assert min(jobs) == 1 and max(jobs) == 60             # c's window starts at frame 1


def test_check4_scoring_counts_added_receptions_as_missed():
    from halfturn.review import score_marks, wilson
    cands = [{"candidate_id": "a", "frame": 100, "track_id": 5}, {"candidate_id": "b", "frame": 300, "track_id": 6},
             {"candidate_id": "c", "frame": 500, "track_id": 7}]
    marks = {"candidates": {"a": "yes", "b": "no", "c": "yes"},
             "added": [{"frame": 105, "track_id": 5},     # the same as candidate a: not a miss
                       {"frame": 305, "track_id": 6},     # b was rejected, so this one was missed
                       {"frame": 650, "track_id": 9}]}    # missed
    s = score_marks(cands, marks)
    assert (s["yes"], s["no"], s["missed"], s["unanswered"]) == (2, 1, 2, 0)
    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.98
