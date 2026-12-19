"""v1.1: the moment the body is read, and the "turning" flag (pure functions, numpy only).

v1.0 read the body at the reception's first frame, the first frame the ball is within reach. Check 3
showed that is early: the ball is still about 2.2 m away, and Hafiz marked the real contact. v1.1 reads
it a fixed delay later (configs/base.yaml contact.delay_s), chosen on check 3's marks as the
development set (results/v11_dev.md) and frozen before check 3b.

The reception itself still starts at the in-reach frame, so the finder and check 4 do not change.
"""
from __future__ import annotations

import numpy as np

from halfturn.orient import circular_mean_deg
from halfturn.synth_geometry import angle_diff_deg


def reading_frame(reach_frame: int, fps: float, delay_s: float) -> int:
    """The frame the body is read at: the in-reach frame plus the delay, rounded to whole frames."""
    return int(reach_frame) + int(round(float(delay_s) * float(fps)))


def angle_at(frames, angles, t: int, touch_frames=(-2, 0)) -> float:
    """Circular mean of the angles (deg) on frames t + touch_frames[0] .. t + touch_frames[1]; nan if none."""
    f, a = np.asarray(frames), np.asarray(angles, float)
    lo, hi = touch_frames
    return circular_mean_deg(a[(f >= t + lo) & (f <= t + hi)])


def turn_deg(frames, angles, t: int, span: int, touch_frames=(-2, 0)) -> float:
    """How far the facing turned (deg, 0..180) between the reading at t - span and the reading at t."""
    a0 = angle_at(frames, angles, t - span, touch_frames)
    a1 = angle_at(frames, angles, t, touch_frames)
    if not (np.isfinite(a0) and np.isfinite(a1)):
        return float("nan")
    return float(angle_diff_deg(a0, a1))


def is_turning(turn: float, threshold_deg: float) -> bool:
    """The reception is flagged as less certain when the body turned more than the threshold."""
    return bool(np.isfinite(turn) and turn > threshold_deg)
