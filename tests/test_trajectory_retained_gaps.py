"""Regression for gaps created by trajectory outlier rejection.

Contracts: SKI-04, STAB-01
"""
import unittest

from src.skialyze.trajectory_smoothing import smooth_trajectory, value_at


class RetainedGapTest(unittest.TestCase):
    def test_outlier_removal_cannot_bridge_a_long_gap(self):
        for smoothing in (0.0, 0.07):
            for right_start in (11, 12):
                with self.subTest(smoothing=smoothing, right_start=right_start):
                    frames = list(range(7)) + list(range(right_start, right_start + 7))
                    samples = [(frame, 100.0, 100.0) for frame in frames]
                    samples.append((7, 1000.0, 100.0))
                    pieces = smooth_trajectory(samples, fps=10, smooth_sec=smoothing)
                    retained = [int(frame) for piece in pieces for frame in piece.t_frames]
                    self.assertEqual(retained, frames)
                    self.assertEqual(sum(piece.n_outliers for piece in pieces), 1)
                    if right_start == 11:
                        self.assertEqual(len(pieces), 1)
                        point = value_at(pieces, 9)
                        self.assertIsNotNone(point)
                        self.assertAlmostEqual(point[0], 100.0)
                        self.assertAlmostEqual(point[1], 100.0)
                    else:
                        self.assertEqual(len(pieces), 2)
                        self.assertIsNone(value_at(pieces, 9))
