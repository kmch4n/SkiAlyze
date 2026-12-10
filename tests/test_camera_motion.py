"""Camera motion between frames and per-shot reference segments.

Specification: docs/spec/ski-trajectory.md §4.

Contracts: SKI-03
"""
import unittest

import cv2
import numpy as np

from src.skialyze.camera_motion import (
    CameraMotionEstimator,
    CameraMotionTracker,
    plausible,
    project,
    segment_lengths,
)

W, H = 640, 360


def textured(seed: int = 0) -> np.ndarray:
    """Blurred noise: plenty of trackable corners at every scale."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (H, W), dtype=np.uint8)
    grey = cv2.GaussianBlur(noise, (0, 0), 2.0)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def similarity(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    """3x3 matrix mapping previous-frame pixels to current-frame pixels."""
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, scale)
    m[:, 2] += (tx, ty)
    return np.vstack([m, [0, 0, 1]])


def warp(frame: np.ndarray, prev_to_cur: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(frame, prev_to_cur[:2], (W, H), borderMode=cv2.BORDER_REFLECT)


class EstimatorTest(unittest.TestCase):

    def assert_recovers(self, estimated: np.ndarray, prev_to_cur: np.ndarray) -> None:
        truth = np.linalg.inv(prev_to_cur)
        for pt in ((100, 80), (540, 80), (320, 180), (100, 300), (540, 300)):
            got, want = project(estimated, pt), project(truth, pt)
            self.assertLess(np.hypot(got[0] - want[0], got[1] - want[1]), 1.0, pt)

    def test_shift_and_zoom_are_recovered_within_one_pixel(self):
        first = textured()
        motion = similarity(1.04, 1.5, 12.0, -7.0)
        estimator = CameraMotionEstimator()
        self.assertFalse(estimator.update(first, []).ok)  # no previous frame
        result = estimator.update(warp(first, motion), [])
        self.assertTrue(result.ok)
        self.assertGreaterEqual(result.inliers, 30)
        self.assertTrue(plausible(result.homography, W, H))
        self.assertAlmostEqual(result.homography[2, 0], 0.0)  # similarity, no perspective
        self.assert_recovers(result.homography, motion)

    def test_masked_person_region_is_ignored(self):
        first = textured(1)
        motion = similarity(1.0, 0.0, 8.0, 0.0)
        second = warp(first, motion)
        # A large "person" patch that moves differently from the background.
        box = (200, 60, 200, 200)
        x, y, w, h = box
        second[y:y + h, x:x + w] = np.roll(first[y:y + h, x:x + w], 25, axis=1)
        estimator = CameraMotionEstimator()
        estimator.update(first, [box])
        result = estimator.update(second, [box])
        self.assertTrue(result.ok)
        self.assert_recovers(result.homography, motion)

    def test_featureless_snow_is_not_an_estimate(self):
        blank = np.full((H, W, 3), 240, np.uint8)
        estimator = CameraMotionEstimator()
        estimator.update(blank, [])
        self.assertFalse(estimator.update(blank, []).ok)


class PlausibilityTest(unittest.TestCase):

    def test_identity_is_plausible(self):
        self.assertTrue(plausible(np.eye(3), W, H))

    def test_large_zoom_or_jump_is_a_scene_cut(self):
        self.assertFalse(plausible(np.diag([1.4, 1.4, 1.0]), W, H))
        jump = np.eye(3)
        jump[0, 2] = 0.3 * W
        self.assertFalse(plausible(jump, W, H))


class TrackerTest(unittest.TestCase):

    def test_chain_maps_into_the_first_frame_of_the_segment(self):
        tracker = CameraMotionTracker(W, H)
        base = textured(2)
        step = similarity(1.0, 0.0, 5.0, 0.0)
        frames = [base, warp(base, step), warp(base, step @ step)]
        steps = [tracker.step(f, []) for f in frames]
        self.assertEqual([s.segment for s in steps], [0, 0, 0])
        self.assertEqual([s.camera_ok for s in steps], [False, True, True])
        ref = project(steps[2].h_to_ref, (300, 150))
        self.assertAlmostEqual(ref[0], 290, delta=1.0)
        self.assertAlmostEqual(ref[1], 150, delta=1.0)

    def test_scene_cut_starts_a_new_segment_with_identity(self):
        tracker = CameraMotionTracker(W, H)
        steps = [tracker.step(f, []) for f in (textured(3), textured(4))]
        self.assertEqual([s.segment for s in steps], [0, 1])
        self.assertFalse(steps[1].camera_ok)
        np.testing.assert_array_equal(steps[1].h_to_ref, np.eye(3))

    def test_segment_lengths(self):
        self.assertEqual(segment_lengths([0, 0, 1, 2, 2, 2]), [2, 1, 3])


if __name__ == "__main__":
    unittest.main()
