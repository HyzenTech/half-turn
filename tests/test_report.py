from halfturn.report import attack_frame, club, parse_half, pressure_band, shares, zone


def test_club_swaps_sides_at_half_time():
    assert club("left", 1) == "A" and club("right", 2) == "A"
    assert club("right", 1) == "B" and club("left", 2) == "B"


def test_parse_half():
    assert parse_half("1 - 01:16") == 1 and parse_half("2 - 44:10") == 2


def test_attack_frame_turns_right_team_half_a_turn():
    assert attack_frame("left", 10, 5, 30) == (10, 5, 30)
    x, y, f = attack_frame("right", 10, 5, 30)
    assert (x, y) == (-10, -5) and f == -150


def test_zone_and_pressure_bands():
    assert zone(-30) == "defensive third" and zone(0) == "middle third" and zone(20) == "attacking third"
    assert pressure_band(2.9) == "under 3 m" and pressure_band(6) == "3 to 6 m" and pressure_band(7) == "over 6 m"
    assert pressure_band(float("nan")) is None


def test_shares_low_sample():
    import pandas as pd
    s = shares(pd.DataFrame({"shape_vp": ["open"] * 3 + ["closed"] * 4}))
    assert s["n"] == 7 and s["low"] and abs(s["open"] - 3 / 7) < 1e-9 and s["half"] == 0


def test_skeleton_pitch_faces_the_given_angle():
    import numpy as np
    from halfturn.report import skeleton_pitch
    X = np.zeros((17, 3))
    X[4] = X[11] = [0.2, 0, 0]      # left hip and shoulder at +x: facing the camera (-z)
    X[1] = X[14] = [-0.2, 0, 0]
    X[10] = [0, -0.8, 0]            # head up (y down)
    for ang in (0, 90, -135):
        P = skeleton_pitch(X, ang)
        across = P[4, :2] - P[1, :2]
        fwd = np.array([across[1], -across[0]])
        assert abs(((np.degrees(np.arctan2(fwd[1], fwd[0])) - ang) + 180) % 360 - 180) < 1e-6
        assert P[10, 2] > 0.7       # head stays up


def _toy_receptions():
    import pandas as pd
    rows = []
    for i in range(20):
        rows.append({"candidate_id": f"c{i}", "clip": f"SNGS-00{i % 3}", "frame": i, "read_frame": i + 8,
                     "game_id": 1, "club": "A" if i < 15 else "B", "split": "test", "half": 1 + (i % 3 == 2),
                     "game_time_start": "1 - 05:00" if i % 3 != 2 else "2 - 50:10",
                     "player": f"#{i % 4}", "shape_vp": ["open", "half", "closed"][i % 3], "shape_2d": "half",
                     "x_att": -40 + 4 * i, "y_att": 0.0, "facing_att": 10.0 * i, "to_goal_vp": 30.0,
                     "opp_m": float(i % 8), "turning": False})
    r = pd.DataFrame(rows)
    from halfturn.report import pressure_band, zone
    r["zone"] = [zone(x) for x in r.x_att]
    r["pressure"] = [pressure_band(d) for d in r.opp_m]
    return r


def test_team_views_partition_the_club():
    from halfturn.report import team_data
    d = team_data(_toy_receptions(), 1, "A")
    views = d["views"]
    assert views[0]["kind"] == "club" and views[0]["q1"]["n"] == 15 == len(d["points"])
    for kind in ("player", "clip"):
        ids = sorted(i for v in views if v["kind"] == kind for i in v["ids"])
        assert ids == list(range(15))                     # every reception in exactly one view of each kind
    for v in views:
        assert len(v["lines"]) == 5
        assert all(d["points"][i]["player"] == v["label"] for i in v["ids"]) if v["kind"] == "player" else True
    clip_labels = [v["label"] for v in views if v["kind"] == "clip"]
    assert clip_labels[2] == "SNGS-002 (second half, 50:10)"


def test_report_page_makes_no_outside_requests():
    import re
    from halfturn.report import team_data
    from halfturn.report_page import render
    page = render(team_data(_toy_receptions(), 1, "A"))
    urls = set(re.findall(r"https?://[^\s\"'<>]+", page))
    assert urls <= {"http://www.w3.org/2000/svg"}            # the SVG namespace string is never fetched
    assert not re.search(r"<img|<link rel=\"stylesheet\"|@import|url\(|<video|\.mp4|\.jpg", page)
    assert "SoccerNet Game State Reconstruction" in page and "No video frames are shown" in page
