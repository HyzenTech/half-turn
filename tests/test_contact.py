"""v1.1 reading moment and turning flag."""
import numpy as np

from halfturn.contact import angle_at, is_turning, reading_frame, turn_deg


def test_reading_frame_is_the_delay_after_the_in_reach_frame():
    assert reading_frame(100, 25, 0.32) == 108
    assert reading_frame(100, 25, 0.0) == 100
    assert reading_frame(100, 50, 0.32) == 116


def test_angle_at_is_a_circular_mean_over_the_touch_frames():
    frames = np.arange(0, 20)
    angles = np.full(20, 10.0)
    angles[[7, 8]] = [179.0, -179.0]                  # across the wrap: the mean is 180, not 0
    a = angle_at(frames, angles, 8, (-1, 0))
    assert abs(abs(a) - 180.0) < 1e-6
    assert abs(angle_at(frames, angles, 15, (-2, 0)) - 10.0) < 1e-6
    assert np.isnan(angle_at(frames, angles, 50, (-2, 0)))


def test_turn_measures_the_change_up_to_the_reading():
    frames = np.arange(0, 30)
    angles = 5.0 * frames                             # turning 5 deg a frame
    assert abs(turn_deg(frames, angles, 20, 4, (0, 0)) - 20.0) < 1e-6
    assert abs(turn_deg(frames, -170 + 0 * frames, 20, 4) - 0.0) < 1e-6
    assert np.isnan(turn_deg(frames, angles, 2, 10, (0, 0)))


def test_turning_flag_needs_more_than_the_threshold():
    assert is_turning(25.0, 20) and not is_turning(20.0, 20) and not is_turning(float("nan"), 20)
