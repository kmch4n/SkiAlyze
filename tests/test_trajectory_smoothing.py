"""Offline smoothing of ski tracks and per-frame trails.

Specification: docs/spec/ski-trajectory.md §5.

Contracts: SKI-04
"""
import unittest

import numpy as np

from src.skialyze.ski_tracking import SkiObservation
from src.skialyze.trajectory_smoothing import (
    hampel_keep,
    smooth_trajectory,
    spline_smooth,
    split_on_gaps,
    value_at,
)
from src.skialyze.two_pass import FrameRecord, SkiTracks, overlay_thickness


def circle(fps: float, seconds: float, noise: float, seed: int = 0):
    """Samples on a circle of radius 100 px, one turn per 2 s, with noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fps * seconds), dtype=float)
    phase = 2 * np.pi * t / (2 * fps)
    truth = np.stack([300 + 100 * np.cos(phase), 200 + 100 * np.sin(phase)], axis=1)
    noisy = truth + rng.normal(0, noise, truth.shape)
    return t, truth, [(ti, x, y) for ti, (x, y) in zip(t, noisy)]


def second_difference(xy: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(xy[:-2] - 2 * xy[1:-1] + xy[2:], axis=1)))


class SmoothingTest(unittest.TestCase):

    def test_gaps_longer_than_half_a_second_split_the_track(self):
        samples = [(t, t, 0.0) for t in list(range(10)) + list(range(30, 40))]
        self.assertEqual([len(p) for p in split_on_gaps(samples, 0.5 * 30)], [10, 10])
        pieces = smooth_trajectory(samples, fps=30)
        self.assertEqual(len(pieces), 2)

    def test_short_pieces_are_dropped(self):
        samples = [(t, t, 0.0) for t in range(5)]
        self.assertEqual(smooth_trajectory(samples, fps=30), [])

    def test_hampel_removes_a_label_swap_spike(self):
        arr = np.array([(t, 100.0 + 0.5 * (t % 2), 50.0) for t in range(30)])
        arr[15, 1] = 160.0
        keep = hampel_keep(arr, half_window=8)
        self.assertFalse(keep[15])
        self.assertEqual(int((~keep).sum()), 1)
        pieces = smooth_trajectory([tuple(r) for r in arr], fps=30)
        self.assertEqual(pieces[0].n_outliers, 1)
        self.assertNotIn(15, pieces[0].t_frames)

    def test_noisy_circle_loses_jitter_but_stays_on_the_curve(self):
        fps = 60.0
        t, truth, samples = circle(fps, 4.0, noise=3.0)
        piece = smooth_trajectory(samples, fps, smooth_sec=0.07)[0]
        raw = np.array([s[1:] for s in samples])
        self.assertLess(second_difference(piece.xy_frames), 0.25 * second_difference(raw))
        offset = np.linalg.norm(piece.xy_frames - truth[piece.t_frames.astype(int)], axis=1)
        self.assertLess(float(np.median(offset)), 2.0)
        self.assertEqual(len(piece.t), (len(piece.t_frames) - 1) * 4 + 1)  # 4x upsampled

    def test_time_scale_behaves_the_same_at_30_and_60_fps(self):
        offsets = []
        for fps in (30.0, 60.0):
            t, truth, samples = circle(fps, 4.0, noise=0.0)
            piece = smooth_trajectory(samples, fps, smooth_sec=0.22)[0]
            mid = slice(len(t) // 4, 3 * len(t) // 4)
            offsets.append(float(np.median(np.linalg.norm(
                piece.xy_frames[mid] - truth[mid], axis=1))))
        self.assertAlmostEqual(offsets[0], offsets[1], delta=0.15 * max(offsets) + 0.05)

    def test_zero_smoothing_joins_the_kept_points(self):
        samples = [(t, float(t), float(t % 3)) for t in range(10)]
        piece = smooth_trajectory(samples, fps=30, smooth_sec=0.0)[0]
        np.testing.assert_allclose(piece.xy_frames, np.array([s[1:] for s in samples]))

    def test_value_at_and_spline_smooth(self):
        piece = smooth_trajectory([(t, float(t), 0.0) for t in range(10)], fps=30)[0]
        self.assertAlmostEqual(value_at([piece], 4.5)[0], 4.5, delta=0.05)
        self.assertIsNone(value_at([piece], 20))
        flat = spline_smooth(np.full(20, 3.0), fps=30, smooth_sec=0.5)
        np.testing.assert_allclose(flat, 3.0, atol=1e-6)


def record(frame: int, segment: int, identity, left=None) -> FrameRecord:
    return FrameRecord(frame, (0, 0, 10, 10), True, identity, None, None,
                       segment=segment, ski=SkiObservation([], left, None))


class TrailTest(unittest.TestCase):

    def test_trails_stay_inside_the_frame_segment_and_identity(self):
        records = [record(f, 0, "1", (float(f), 0.0)) for f in range(1, 11)]
        records += [record(f, 1, "1", (float(f), 50.0)) for f in range(11, 21)]
        records += [record(f, 1, "2", (float(f), 90.0)) for f in range(21, 31)]
        tracks = SkiTracks(records, fps=30, smooth_sec=0.07)
        seg1 = tracks.trails(records[15])["left"]
        self.assertEqual(len(seg1), 1)
        self.assertTrue(np.allclose(seg1[0][:, 1], 50.0, atol=1.0))
        self.assertLessEqual(seg1[0][:, 0].max(), records[15].frame + 1e-6)
        other = tracks.trails(records[25])["left"]
        self.assertTrue(np.allclose(other[0][:, 1], 90.0, atol=1.0))
        self.assertEqual(tracks.trails(records[0])["left"], [])  # one point is not a line
        self.assertEqual(tracks.trails(records[0])["right"], [])

    def test_trail_width_unit(self):
        self.assertEqual(overlay_thickness(1280, portrait=False), 1)
        self.assertEqual(overlay_thickness(3840, portrait=False), 3)
        self.assertEqual(overlay_thickness(720, portrait=True), 2)


if __name__ == "__main__":
    unittest.main()
