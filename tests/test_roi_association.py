"""YOLO ROI pose is used only for the requested person (#64).

Specification: docs/spec/pose-backends-and-data-contracts.md §4 step 4.

Contracts: BACK-01
"""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.skialyze.backends import yolo11_backend
from src.skialyze.backends.yolo11_backend import ROI_MATCH_MIN_IOU, Yolo11Backend

ROI = np.zeros((100, 100, 3), dtype=np.uint8)


class FakeModel:
    """Ultralytics stand-in returning fixed pose boxes; each keypoint set is
    filled with its box index so the chosen person is easy to read back."""

    def __init__(self, boxes, confidences=None):
        self.boxes = boxes
        self.confidences = confidences or [0.9] * len(boxes)
        self.calls = 0

    def __call__(self, roi, **kwargs):
        self.calls += 1
        count = len(self.boxes)
        model = self

        class Keypoints:
            xyn = torch.tensor([[[0.1 * (i + 1), 0.5]] * 17 for i in range(count)])
            conf = torch.ones((count, 17))

        class Boxes:
            xyxy = torch.tensor(model.boxes, dtype=torch.float32)
            conf = torch.tensor(model.confidences)

        class Result:
            keypoints = Keypoints()
            boxes = Boxes()

        return [Result()]


def _backend(model) -> Yolo11Backend:
    backend = Yolo11Backend.__new__(Yolo11Backend)
    backend._model = model
    backend._yolo_device = "cpu"
    backend._yolo_half = False
    return backend


def _chosen(landmarks):
    """Return the index of the pose box whose keypoints were used."""
    return int(round(landmarks[0].x / 0.1)) - 1


class RoiAssociationTest(unittest.TestCase):

    def test_threshold_constant(self):
        self.assertEqual(ROI_MATCH_MIN_IOU, 0.3)

    def test_single_bystander_without_overlap_is_rejected(self):
        # The #64 scenario: the only pose box is a bystander beside the target.
        backend = _backend(FakeModel([[0, 10, 28, 90]]))
        self.assertIsNone(backend._infer_landmarks(ROI, target_box=(30, 10, 40, 80)))

    def test_single_matching_box_is_accepted(self):
        backend = _backend(FakeModel([[32, 12, 70, 88]]))
        landmarks = backend._infer_landmarks(ROI, target_box=(30, 10, 40, 80))
        self.assertEqual(_chosen(landmarks), 0)

    def test_iou_boundary(self):
        target = (0, 0, 100, 10)                     # area 1000
        # Pose box x 0..30 inside the target: IoU = 300 / 1000 = 0.3 exactly.
        at = _backend(FakeModel([[0, 0, 30, 10]]))
        self.assertIsNotNone(at._infer_landmarks(ROI, target_box=target))
        # x 0..29: IoU 0.29 is just below the threshold.
        below = _backend(FakeModel([[0, 0, 29, 10]]))
        self.assertIsNone(below._infer_landmarks(ROI, target_box=target))

    def test_crowd_with_only_weak_overlaps_is_rejected(self):
        # Best IoU 0.2: nearest-centre fallback must not pick anyone.
        boxes = [[0, 0, 20, 10], [80, 80, 100, 100]]
        backend = _backend(FakeModel(boxes))
        self.assertIsNone(backend._infer_landmarks(ROI, target_box=(0, 0, 100, 10)))

    def test_crowd_uses_best_overlap_not_confidence(self):
        boxes = [[0, 0, 30, 30], [62, 62, 100, 100]]
        backend = _backend(FakeModel(boxes, confidences=[0.99, 0.5]))
        landmarks = backend._infer_landmarks(ROI, target_box=(65, 65, 35, 35))
        self.assertEqual(_chosen(landmarks), 1)

    def test_without_a_target_the_most_confident_person_is_used(self):
        boxes = [[0, 0, 10, 10], [50, 50, 60, 60]]
        backend = _backend(FakeModel(boxes, confidences=[0.4, 0.8]))
        self.assertEqual(_chosen(backend._infer_landmarks(ROI)), 1)
        single = _backend(FakeModel([[0, 0, 10, 10]]))
        self.assertEqual(_chosen(single._infer_landmarks(ROI)), 0)


class EstimateRejectionTest(unittest.TestCase):

    FRAME = np.zeros((200, 200, 3), dtype=np.uint8)

    def setUp(self):
        # Pin the documented ROI padding so a developer's .env cannot move it.
        patcher = patch.object(yolo11_backend, "ROI_PADDING_RATIO", 0.3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_bystander_only_roi_returns_no_pose(self):
        # Target (60, 60, 40, 80) gets a padded ROI starting at (48, 36); the
        # only pose box sits in the padding, left of the target.
        backend = _backend(FakeModel([[0, 10, 10, 90]]))
        with patch.object(yolo11_backend, "FLIP_TTA_ENABLED", False):
            self.assertEqual(backend.estimate(self.FRAME, (60, 60, 40, 80)), (None, None))

    def test_flipped_pass_without_a_match_keeps_the_original(self):
        backend = _backend(FakeModel([[12, 24, 52, 104]]))   # matches the target
        original = backend._infer_landmarks
        calls = []

        def infer(roi, target_box=None):
            calls.append(target_box)
            return original(roi, target_box) if len(calls) == 1 else None

        with patch.object(yolo11_backend, "FLIP_TTA_ENABLED", True), \
                patch.object(backend, "_infer_landmarks", side_effect=infer), \
                patch.object(backend, "_merge_flipped",
                             side_effect=AssertionError("must not merge")):
            entry, _analysis = backend.estimate(self.FRAME, (60, 60, 40, 80))
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["detection_bbox"], (60, 60, 40, 80))


if __name__ == "__main__":
    unittest.main()
