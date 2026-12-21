"""Offline smoothing of per-ski trajectories and of the stabilized crop.

Contract: docs/spec/ski-trajectory.md §5 (SKI-04).

The whole clip is available after analysis, so each trajectory is
smoothed over time with both past and future samples:

1. Split the samples wherever a gap is longer than ``max_gap_sec``; a
   spline never bridges a long dropout.
2. Remove outliers with a Hampel filter (rolling median +- k * MAD), which
   drops short spikes such as left/right label swaps.
3. Recheck surviving samples for gaps before fitting a cubic smoothing spline to x(t) and y(t) separately.

The spline strength is expressed as a time scale ``smooth_sec``: the
equivalent-kernel half-width of a smoothing spline with one sample per
frame is about ``lam ** 0.25`` frames, so ``lam = (smooth_sec * fps) ** 4``.
Both the data term and the roughness penalty are in pixels squared, so
the result does not depend on image scale.

The smoothed curve follows the data. It does not impose arcs or turn
shapes, so a genuinely irregular turn stays irregular.

Keep ``smooth_sec`` small. The spline attenuates a turn of frequency f
by about ``1 / (1 + lam * (2 pi f / fps) ** 4)``; at 0.22 s that cut the
turn apexes enough to move the drawn point 0.1-0.15 person heights off
the boots (median, 0.67 on video2), while 0.07 s already removed nearly
all frame-to-frame jitter (ski-trajectory.md §9).
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import make_smoothing_spline

Sample = Tuple[float, float, float]  # (frame_index, x, y)


@dataclass
class SmoothPiece:
    """One continuous smoothed run of a trajectory."""

    t: np.ndarray        # dense frame times (sub-frame for drawing)
    xy: np.ndarray       # dense smoothed points, shape (N, 2)
    t_frames: np.ndarray  # the original frame indices kept after outlier removal
    xy_frames: np.ndarray  # smoothed value at those frames
    n_outliers: int


def split_on_gaps(samples: Sequence[Sample], max_gap_frames: float) -> List[np.ndarray]:
    """Sort samples by time and cut wherever consecutive times differ by more than the gap."""
    if not samples:
        return []
    arr = np.array(sorted(samples), float)
    return _split_sorted_array(arr, max_gap_frames)


def _split_sorted_array(arr: np.ndarray, max_gap_frames: float) -> List[np.ndarray]:
    cuts = np.nonzero(np.diff(arr[:, 0]) > max_gap_frames)[0] + 1
    return list(np.split(arr, cuts))


def hampel_keep(arr: np.ndarray, half_window: float, k: float = 3.0,
                min_mad: float = 1.0) -> np.ndarray:
    """Boolean mask of samples that are not Hampel outliers in x or y.

    The window holds the samples within ``half_window`` frames of time
    (column 0) of each sample, so missing frames do not widen it.
    """
    keep = np.ones(len(arr), bool)
    t = arr[:, 0]
    lo = np.searchsorted(t, t - half_window, side="left")
    hi = np.searchsorted(t, t + half_window, side="right")
    for col in (1, 2):
        v = arr[:, col]
        for i in range(len(v)):
            w = v[lo[i]:hi[i]]
            med = np.median(w)
            mad = np.median(np.abs(w - med))
            if abs(v[i] - med) > k * 1.4826 * max(mad, min_mad):
                keep[i] = False
    return keep


def smooth_trajectory(samples: Sequence[Sample], fps: float, smooth_sec: float = 0.07,
                      max_gap_sec: float = 0.5, hampel_sec: float = 0.25,
                      upsample: int = 4) -> List[SmoothPiece]:
    """Smooth one side's samples (one segment and one person) into pieces."""
    pieces: List[SmoothPiece] = []
    lam = (smooth_sec * fps) ** 4 if smooth_sec > 0 else 0.0
    max_gap_frames = max_gap_sec * fps
    for arr in split_on_gaps(samples, max_gap_frames):
        if len(arr) < 6:
            continue
        keep = hampel_keep(arr, max(2.0, hampel_sec * fps))
        kept = arr[keep]
        # make_smoothing_spline needs strictly increasing, distinct times.
        if len(kept) < 6 or np.any(np.diff(kept[:, 0]) <= 0):
            continue
        outliers = int((~keep).sum())
        for part in _split_sorted_array(kept, max_gap_frames):
            if len(part) < 6:
                continue
            t = part[:, 0]
            dense_t = np.linspace(t[0], t[-1], (len(t) - 1) * upsample + 1)
            if lam > 0:
                fx = make_smoothing_spline(t, part[:, 1], lam=lam)
                fy = make_smoothing_spline(t, part[:, 2], lam=lam)
                dense = np.stack([fx(dense_t), fy(dense_t)], axis=1)
                at_frames = np.stack([fx(t), fy(t)], axis=1)
            else:
                dense = np.stack([np.interp(dense_t, t, part[:, 1]),
                                  np.interp(dense_t, t, part[:, 2])], axis=1)
                at_frames = part[:, 1:]
            pieces.append(SmoothPiece(dense_t, dense, t, at_frames, outliers))
            # Count this original group's rejected samples only once.
            outliers = 0
    return pieces


def value_at(pieces: Sequence[SmoothPiece], t: float) -> Optional[Tuple[float, float]]:
    """Smoothed point at time ``t`` (frames), or None outside every piece."""
    for piece in pieces:
        if piece.t[0] <= t <= piece.t[-1]:
            return (float(np.interp(t, piece.t, piece.xy[:, 0])),
                    float(np.interp(t, piece.t, piece.xy[:, 1])))
    return None


def spline_smooth(values: np.ndarray, fps: float, smooth_sec: float) -> np.ndarray:
    """Smooth equally spaced samples (one per frame) with the same spline."""
    values = np.asarray(values, float)
    if smooth_sec <= 0 or len(values) < 6:
        return values.copy()
    t = np.arange(len(values), dtype=float)
    return make_smoothing_spline(t, values, lam=(smooth_sec * fps) ** 4)(t)
