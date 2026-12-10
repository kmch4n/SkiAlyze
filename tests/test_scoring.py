"""Scoring revision 3: degenerate/non-finite geometry, bounds and score_version (#25).

Specification: docs/spec/pose-scoring.md §2.1, §3, §4, §5 and §7.

Contracts: SCORE-01, SCORE-03
"""
import math
import unittest

from src.skialyze import pose_analyzer as pa
from src.skialyze.pose_topology import COCO_17, MHR_BODY

NAN, INF = float("nan"), float("inf")
METRICS = ("left_knee", "right_knee", "left_hip", "right_hip",
           "shoulder_tilt", "left_ankle", "right_ankle")


class _Lm:
    def __init__(self, x, y, visibility=1.0, x3d=None, y3d=None, z3d=None):
        self.x, self.y, self.visibility = x, y, visibility
        if x3d is not None:
            self.x3d, self.y3d, self.z3d = x3d, y3d, z3d


# A plausible COCO-17 skier (normalized ROI coordinates).
_COCO_POINTS = {
    "left_shoulder": (0.40, 0.20), "right_shoulder": (0.60, 0.20),
    "left_hip": (0.40, 0.50), "right_hip": (0.60, 0.50),
    "left_knee": (0.50, 0.70), "right_knee": (0.70, 0.70),
    "left_ankle": (0.40, 0.90), "right_ankle": (0.60, 0.90),
}


def _coco(overrides=None):
    points = dict(_COCO_POINTS, **(overrides or {}))
    landmarks = [_Lm(0.05 * i, 0.03 * i) for i in range(COCO_17.num_landmarks)]
    for name, (x, y) in points.items():
        landmarks[COCO_17.indices[name]] = _Lm(x, y)
    return landmarks


def _analyze_coco(overrides=None):
    return pa.analyze_ski_pose(_coco(overrides), 1000, 1000, 0.5, 0.3, topology=COCO_17)


def _graded(result):
    return [k for k in METRICS if result["evaluations"][k]["status"] != "info"]


class AngleFunctionTest(unittest.TestCase):

    def test_calculate_angle_values(self):
        self.assertAlmostEqual(pa.calculate_angle((1, 0), (0, 0), (0, 1)), 90.0)
        self.assertAlmostEqual(pa.calculate_angle((1, 0, 0), (0, 0, 0), (-1, 0, 0)), 180.0)

    def test_zero_length_vector_is_missing(self):
        self.assertIsNone(pa.calculate_angle((1, 1), (1, 1), (2, 2)))
        self.assertIsNone(pa.calculate_angle((0, 0), (1, 1), (1, 1)))

    def test_non_finite_points_are_missing(self):
        for bad in (NAN, INF, -INF):
            with self.subTest(value=bad):
                self.assertIsNone(pa.calculate_angle((bad, 1), (0, 0), (1, 0)))
                self.assertIsNone(pa.calculate_angle((1, 0, 0), (0, 0, bad), (0, 1, 0)))
                self.assertIsNone(pa.calculate_horizontal_angle((0, bad), (10, 0)))

    def test_missing_points_are_missing(self):
        self.assertIsNone(pa.calculate_angle(None, (0, 0), (1, 0)))
        self.assertIsNone(pa.calculate_horizontal_angle(None, (1, 0)))

    def test_coincident_shoulders_are_missing(self):
        self.assertIsNone(pa.calculate_horizontal_angle((5, 5), (5, 5)))


class EvaluatorBoundaryTest(unittest.TestCase):
    """Exact thresholds of pose-scoring.md §3 (unchanged by revision 3)."""

    def _check(self, evaluator, cases):
        for angle, status in cases:
            with self.subTest(evaluator=evaluator.__name__, angle=angle):
                self.assertEqual(evaluator(angle)[0], status)

    def test_knee(self):
        self._check(pa.evaluate_knee_angle, [
            (79.99, "bad"), (80.0, "warning"), (89.99, "warning"), (90.0, "good"),
            (120.0, "good"), (120.01, "warning"), (140.0, "warning"), (140.01, "bad"),
        ])

    def test_hip(self):
        self._check(pa.evaluate_hip_angle, [
            (89.99, "bad"), (90.0, "warning"), (99.99, "warning"), (100.0, "good"),
            (130.0, "good"), (130.01, "warning"), (150.0, "warning"), (150.01, "bad"),
        ])

    def test_ankle(self):
        self._check(pa.evaluate_ankle_angle, [
            (69.99, "bad"), (70.0, "good"), (90.0, "good"), (90.01, "warning"),
            (110.0, "warning"), (110.01, "bad"),
        ])


class AnalyzeSkiPoseRevision3Test(unittest.TestCase):

    def test_baseline_grades_five_coco_metrics_and_reports_the_version(self):
        result = _analyze_coco()
        self.assertEqual(len(_graded(result)), 5)
        self.assertEqual(result["score_version"], pa.SCORE_VERSION)
        self.assertEqual(pa.SCORE_VERSION, 3)
        for key in ("left_ankle", "right_ankle"):
            self.assertEqual(result["evaluations"][key]["status"], "info")

    def test_score_is_the_truncated_mean_over_graded_metrics(self):
        result = _analyze_coco()
        points = {"good": 100, "warning": 50, "bad": 0}
        grades = [points[result["evaluations"][k]["status"]] for k in _graded(result)]
        self.assertEqual(result["score"], int(sum(grades) / len(grades)))

    def test_degenerate_knee_is_excluded_from_the_score(self):
        result = _analyze_coco({"left_knee": _COCO_POINTS["left_hip"]})
        self.assertEqual(result["evaluations"]["left_knee"]["status"], "info")
        self.assertEqual(result["evaluations"]["left_hip"]["status"], "info")
        self.assertEqual(len(_graded(result)), 3)

    def test_coincident_shoulders_make_only_shoulder_tilt_missing(self):
        result = _analyze_coco({"right_shoulder": _COCO_POINTS["left_shoulder"]})
        self.assertEqual(result["evaluations"]["shoulder_tilt"]["status"], "info")
        self.assertEqual(result["angles"]["shoulder_tilt"], 0.0)

    def test_non_finite_2d_landmark_makes_its_metrics_missing_without_raising(self):
        result = _analyze_coco({"left_shoulder": (NAN, 0.2)})
        self.assertIsNotNone(result)
        for key in ("left_hip", "shoulder_tilt"):
            self.assertEqual(result["evaluations"][key]["status"], "info")
        self.assertEqual(result["evaluations"]["left_knee"]["status"] != "info", True)
        self.assertIsNone(result["shoulder_center"])
        self.assertIsNotNone(result["hip_center"])
        self.assertEqual(result["torso_center"], result["hip_center"])

    def test_non_finite_3d_landmark_makes_its_metrics_missing(self):
        landmarks = [_Lm(0.5, 0.05 + 0.01 * i, x3d=0.0, y3d=0.01 * i, z3d=2.0)
                     for i in range(MHR_BODY.num_landmarks)]
        idx = MHR_BODY.indices
        knee = landmarks[idx["left_knee"]]
        landmarks[idx["left_knee"]] = _Lm(knee.x, knee.y, x3d=NAN, y3d=knee.y3d, z3d=knee.z3d)
        result = pa.analyze_ski_pose(landmarks, 200, 400, topology=MHR_BODY)
        for key in ("left_knee", "left_hip", "left_ankle"):
            self.assertEqual(result["evaluations"][key]["status"], "info")
        for key in ("right_knee", "right_hip", "right_ankle"):
            self.assertNotEqual(result["evaluations"][key]["status"], "info")
        self.assertTrue(all(math.isfinite(v) for v in result["angles"].values()))

    def test_no_graded_metric_gives_score_zero(self):
        landmarks = _coco()
        for lm in landmarks:
            lm.visibility = 0.0
        result = pa.analyze_ski_pose(landmarks, 1000, 1000, 0.5, 0.3, topology=COCO_17)
        self.assertEqual(_graded(result), [])
        self.assertEqual(result["score"], 0)

    def test_short_landmark_list_still_returns_none(self):
        self.assertIsNone(pa.analyze_ski_pose(_coco()[:5], 1000, 1000, topology=COCO_17))

    def test_unexpected_errors_propagate(self):
        class Boom(Exception):
            """Test-only error: must not be swallowed by the analyzer."""

        class BrokenLandmark:
            def __getattr__(self, _name):
                raise Boom

        landmarks = _coco()
        landmarks[COCO_17.indices["left_hip"]] = BrokenLandmark()
        with self.assertRaises(Boom):
            pa.analyze_ski_pose(landmarks, 1000, 1000, topology=COCO_17)


if __name__ == "__main__":
    unittest.main()
