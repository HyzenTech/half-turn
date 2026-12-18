import numpy as np

from halfturn.smooth import smooth_track, window_grid


def test_smoothing_reduces_jitter_fills_gaps_and_ignores_unsure_points():
    rng = np.random.default_rng(0)
    T = 51
    t = np.arange(T)
    truth = np.stack([100 + 30 * np.sin(t / 8), 200 + 2 * t], 1)[:, None, :]      # (T, 1, 2)
    xy = truth + rng.normal(0, 2.0, truth.shape)
    score = np.full((T, 1), 0.9)
    xy[20:23] = np.nan; score[20:23] = 0                       # a 3-frame gap
    xy[35] += 60; score[35] = 0.1                              # a wild, unsure point
    sm, sup = smooth_track(xy, score)
    err_raw = np.nanmean(np.abs(xy - truth)[np.r_[0:20, 23:35, 36:T]])
    err_sm = np.mean(np.abs(sm - truth))
    assert np.all(np.isfinite(sm)) and err_sm < 0.7 * err_raw
    assert np.abs(sm[21] - truth[21]).max() < 6                 # the gap is filled within 3 sigma of the 2 px noise
    assert np.abs(sm[35] - truth[35]).max() < 4                 # the unsure point is ignored


def test_no_guess_without_support():
    xy = np.full((10, 1, 2), np.nan)
    score = np.zeros((10, 1))
    xy[0], score[0] = 5, 0.9
    sm, sup = smooth_track(xy, score)
    assert np.isnan(sm[9]).all() and sup[9, 0] == 0


def test_window_grid_marks_missing_frames():
    frames, xy, sc = window_grid(np.array([10, 11, 13]), np.ones((3, 17, 2)), np.ones((3, 17)))
    assert list(frames) == [10, 11, 12, 13] and np.isnan(xy[2]).all() and sc[2].sum() == 0
