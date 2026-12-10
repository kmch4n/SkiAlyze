"""Regression tests for shoulder-tilt measurement and grading (Issue #12).

Specification: docs/spec/pose-scoring.md §2 "Shoulder tilt" (scoring revision 2).

Contracts: SCORE-02
"""
import unittest

from src.skialyze.pose_analyzer import (
    analyze_ski_pose,
    calculate_horizontal_angle,
    evaluate_shoulder_tilt,
)
from src.skialyze.pose_topology import COCO_17


class _Landmark:
    """Minimal 2D landmark shim with the attributes the analyzer reads."""

    def __init__(self, x: float, y: float, visibility: float = 1.0):
        self.x = x
        self.y = y
        self.visibility = visibility


class CalculateHorizontalAngleTest(unittest.TestCase):
    """``calculate_horizontal_angle(left_shoulder, right_shoulder)``."""

    def test_level_line_reads_zero_in_frontal_view(self):
        # Frontal view: the person's left shoulder appears on the image right.
        self.assertAlmostEqual(calculate_horizontal_angle((260, 100), (140, 100)), 0.0)

    def test_level_line_reads_zero_in_back_view(self):
        self.assertAlmostEqual(calculate_horizontal_angle((140, 100), (260, 100)), 0.0)

    def test_magnitude_is_independent_of_image_ordering(self):
        frontal = calculate_horizontal_angle((260, 100), (140, 104))
        back = calculate_horizontal_angle((140, 100), (260, 104))
        self.assertAlmostEqual(abs(frontal), abs(back))
        self.assertLess(abs(frontal), 2.0)

    def test_right_shoulder_higher_on_screen_is_positive(self):
        # Right shoulder (p2) has the smaller image y in both views.
        self.assertAlmostEqual(calculate_horizontal_angle((260, 120), (140, 0)), 45.0)
        self.assertAlmostEqual(calculate_horizontal_angle((140, 120), (260, 0)), 45.0)

    def test_left_shoulder_higher_on_screen_is_negative(self):
        self.assertAlmostEqual(calculate_horizontal_angle((260, 0), (140, 120)), -45.0)
        self.assertAlmostEqual(calculate_horizontal_angle((140, 0), (260, 120)), -45.0)

    def test_result_stays_within_plus_minus_ninety(self):
        for p1, p2 in [
            ((260, 100), (140, 99)),
            ((260, 100), (140, 101)),
            ((100, 100), (100, 0)),
            ((100, 0), (100, 100)),
            ((0, 0), (-10, 1)),
        ]:
            with self.subTest(p1=p1, p2=p2):
                self.assertLessEqual(abs(calculate_horizontal_angle(p1, p2)), 90.0)

    def test_vertical_line_reads_ninety(self):
        self.assertAlmostEqual(calculate_horizontal_angle((100, 100), (100, 0)), 90.0)
        self.assertAlmostEqual(calculate_horizontal_angle((100, 0), (100, 100)), -90.0)


class EvaluateShoulderTiltBoundaryTest(unittest.TestCase):
    """Threshold boundaries are unchanged by revision 2."""

    def test_boundaries(self):
        cases = [
            (0.0, "good"), (10.0, "good"), (-10.0, "good"),
            (10.01, "warning"), (20.0, "warning"), (-20.0, "warning"),
            (20.01, "bad"), (-20.01, "bad"), (90.0, "bad"), (-90.0, "bad"),
        ]
        for angle, status in cases:
            with self.subTest(angle=angle):
                self.assertEqual(evaluate_shoulder_tilt(angle)[0], status)


def _coco_landmarks(left_shoulder, right_shoulder):
    """Build 17 visible COCO landmarks with given normalized shoulder points."""
    landmarks = [_Landmark(0.5, 0.5) for _ in range(COCO_17.num_landmarks)]
    idx = COCO_17.indices
    landmarks[idx["left_shoulder"]] = _Landmark(*left_shoulder)
    landmarks[idx["right_shoulder"]] = _Landmark(*right_shoulder)
    return landmarks


class AnalyzeSkiPoseShoulderTest(unittest.TestCase):
    """End-to-end shoulder grading through ``analyze_ski_pose``."""

    def _analyze(self, left_shoulder, right_shoulder):
        return analyze_ski_pose(
            _coco_landmarks(left_shoulder, right_shoulder),
            200,
            400,
            visibility_threshold=0.5,
            visibility_threshold_legs=0.3,
            topology=COCO_17,
        )

    def test_frontal_level_shoulders_are_graded_good(self):
        result = self._analyze((0.7, 0.25), (0.3, 0.25))
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["angles"]["shoulder_tilt"], 0.0)
        self.assertEqual(result["evaluations"]["shoulder_tilt"]["status"], "good")

    def test_frontal_and_back_views_grade_identically(self):
        # Right shoulder slightly lower in both views: same signed angle.
        frontal = self._analyze((0.7, 0.25), (0.3, 0.26))
        back = self._analyze((0.3, 0.25), (0.7, 0.26))
        self.assertEqual(
            frontal["evaluations"]["shoulder_tilt"],
            back["evaluations"]["shoulder_tilt"],
        )
        self.assertAlmostEqual(
            frontal["angles"]["shoulder_tilt"],
            back["angles"]["shoulder_tilt"],
        )
        self.assertLess(frontal["angles"]["shoulder_tilt"], 0.0)

    def test_frontal_warning_band_is_graded_tilted(self):
        # Right shoulder about 15 degrees lower on screen in a frontal view.
        result = self._analyze((0.7, 0.25), (0.3, 0.3036))
        tilt = result["angles"]["shoulder_tilt"]
        self.assertTrue(-20.0 <= tilt < -10.0, tilt)
        self.assertEqual(result["evaluations"]["shoulder_tilt"]["status"], "warning")


if __name__ == "__main__":
    unittest.main()
