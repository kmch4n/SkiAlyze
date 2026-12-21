"""Paired pilot evaluator tests; no footage, model, or native packages.

Contracts: BENCH-01
"""
import unittest

from tools.score_pose_pilot import score


def slots(*points):
    return list(points) + [None] * (17 - len(points))


def row(frame_id="A", roi=None, full=None):
    return {
        "frame_id": frame_id,
        "target_bbox_diagonal_px": 10,
        "visible_joints": slots([0, 0], [2, 0]),
        "roi": roi or {"state": "correct", "joints": slots([3, 4], [2, 0])},
        "full_frame": full or {"state": "correct", "joints": slots([0, 0])},
    }


class PairedPosePilotTest(unittest.TestCase):
    def test_coverage_and_error_use_distinct_denominators(self):
        result = score([row(), row("B", roi={"state": "wrong"}, full={"state": "missing"})])
        self.assertEqual(result["eligible_visible_joints"], 4)
        self.assertEqual(result["paired_visible_joints"], 1)
        self.assertEqual(result["median_paired_delta_roi_minus_full_frame"], 0.5)
        roi = result["modes"]["roi"]
        self.assertEqual(roi["visible_joint_coverage"], 0.5)
        self.assertEqual(roi["median_normalized_error"], 0.25)
        self.assertEqual(roi["target_outcomes"]["wrong"], 1)
        self.assertEqual(result["modes"]["full_frame"]["visible_joint_coverage"], 0.25)

    def test_no_valid_predictions_is_not_perfect(self):
        result = score([row(roi={"state": "ambiguous"}, full={"state": "missing"})])
        self.assertEqual(result["paired_visible_joints"], 0)
        self.assertIsNone(result["median_paired_delta_roi_minus_full_frame"])
        self.assertEqual(result["modes"]["roi"]["visible_joint_coverage"], 0)
        self.assertIsNone(result["modes"]["roi"]["median_normalized_error"])

    def test_duplicate_frame_and_invalid_truth_are_rejected(self):
        with self.assertRaises(ValueError):
            score([row(), row()])
        invalid = row()
        invalid["visible_joints"][1] = [float("nan"), 0]
        with self.assertRaises(ValueError):
            score([invalid])
