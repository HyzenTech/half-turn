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
