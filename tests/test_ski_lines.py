"""Ski lines, left/right labels and tracked points per frame.

Specification: docs/spec/ski-trajectory.md §3.

Contracts: SKI-02
"""
import unittest

import numpy as np
import torch

from src.skialyze.pose_topology import COCO_17
from src.skialyze.ski_lines import build_ski_lines, project_onto, side_points
from src.skialyze.ski_tracking import (
    SkiObserver,
    entry_ankles,
    masks_near_anchor,
    search_region,
)
from tests.fakes import FakeLandmark


def strip(x0: float, x1: float, y: float, half: float = 1.0, step: float = 0.5) -> np.ndarray:
    """Pixels of a horizontal ski from ``x0`` to ``x1`` centred on ``y``."""
    xs = np.arange(x0, x1, step)
    ys = np.arange(y - half, y + half + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


class SkiLineSplitTest(unittest.TestCase):

    def test_bimodal_mask_splits_into_two_lines_labelled_by_ankles(self):
        # One mask covering two parallel skis 10 px apart (y=100 and y=110).
        pooled = np.concatenate([strip(0, 100, 100), strip(0, 100, 110)])
        lines = build_ski_lines([pooled], left_ankle=(50, 92), right_ankle=(50, 104), prev={})
        self.assertEqual(sorted(line.side for line in lines), ["left", "right"])
        by_side = {line.side: line for line in lines}
        self.assertAlmostEqual(by_side["left"].center[1], 100, delta=0.5)
        self.assertAlmostEqual(by_side["right"].center[1], 110, delta=0.5)

    def test_ankle_order_not_distance_decides_the_sides(self):
        # Both ankles sit above both skis (common height offset): the order
        # across the skis decides, so the swap below flips the labels.
        pooled = np.concatenate([strip(0, 100, 100), strip(0, 100, 110)])
        lines = build_ski_lines([pooled], left_ankle=(50, 80), right_ankle=(50, 70), prev={})
        by_side = {line.side: line for line in lines}
        self.assertAlmostEqual(by_side["left"].center[1], 110, delta=0.5)

    def test_single_elongated_mask_stays_one_shared_line(self):
        lines = build_ski_lines([strip(0, 100, 100)], (40, 95), (60, 95), prev={})
        self.assertEqual([line.side for line in lines], ["both"])

    def test_touching_skis_without_gap_stay_one_shared_line(self):
        pooled = np.concatenate([strip(0, 100, 100, half=2.0), strip(0, 100, 104, half=2.0)])
        lines = build_ski_lines([pooled], (40, 95), (60, 95), prev={})
        self.assertEqual([line.side for line in lines], ["both"])

    def test_two_separate_elongated_masks_are_the_two_skis(self):
        a, b = strip(0, 100, 100), strip(0, 100, 130)
        lines = build_ski_lines([a, b], left_ankle=(50, 125), right_ankle=(50, 95), prev={})
        by_side = {line.side: line for line in lines}
        self.assertAlmostEqual(by_side["left"].center[1], 130, delta=0.5)

    def test_continuity_labels_without_both_ankles(self):
        a, b = strip(0, 100, 100), strip(0, 100, 130)
        lines = build_ski_lines([a, b], None, None, prev={"left": (50, 129), "right": (50, 101)})
        by_side = {line.side: line for line in lines}
        self.assertAlmostEqual(by_side["left"].center[1], 130, delta=0.5)

    def test_one_ankle_goes_to_the_nearer_line(self):
        a, b = strip(0, 100, 100), strip(0, 100, 130)
        lines = build_ski_lines([a, b], None, (50, 127), prev={})
        by_side = {line.side: line for line in lines}
        self.assertAlmostEqual(by_side["right"].center[1], 130, delta=0.5)

    def test_without_cues_the_smaller_centre_x_is_left(self):
        a, b = strip(100, 200, 100), strip(0, 100, 130)
        lines = build_ski_lines([a, b], None, None, prev={})
        by_side = {line.side: line for line in lines}
        self.assertLess(by_side["left"].center[0], by_side["right"].center[0])


class TrackedPointTest(unittest.TestCase):

    def test_ankle_is_projected_onto_its_own_line(self):
        pooled = np.concatenate([strip(0, 100, 100), strip(0, 100, 110)])
        lines = build_ski_lines([pooled], (30, 92), (70, 104), prev={})
        points = side_points(lines, (30, 92), (70, 104))
        self.assertAlmostEqual(points["left"][0], 30, delta=0.5)
        self.assertAlmostEqual(points["left"][1], 100, delta=0.5)
        self.assertAlmostEqual(points["right"][1], 110, delta=0.5)

    def test_side_without_ankle_has_no_point(self):
        lines = build_ski_lines([strip(0, 100, 100)], (40, 95), None, prev={})
        points = side_points(lines, (40, 95), None)
        self.assertIn("left", points)
        self.assertNotIn("right", points)

    def test_projection_is_clipped_to_the_segment(self):
        line = build_ski_lines([strip(0, 100, 100)], None, None, prev={})[0]
        x, _ = project_onto(line, (500, 100))
        self.assertLessEqual(x, 100)


class _Masks:
    def __init__(self, data):
        self.data = torch.from_numpy(data)


class _Result:
    def __init__(self, masks):
        self.masks = None if masks is None else _Masks(np.array(masks, np.float32))


class FakeSegmenter:
    """Returns ``masks_for(roi)`` as Ultralytics-like ``masks.data``."""

    def __init__(self, masks_for):
        self.masks_for = masks_for
        self.rois = []

    def __call__(self, roi, **kwargs):
        self.rois.append(roi.shape[:2])
        masks = self.masks_for(roi)
        return [_Result(masks if masks else None)]


class SkiObserverTest(unittest.TestCase):

    def test_search_region_expands_sideways_and_down_and_clips(self):
        self.assertEqual(search_region((100, 50, 50, 100), 400, 300), (60, 50, 190, 185))
        self.assertEqual(search_region((0, 250, 50, 100), 400, 300), (0, 250, 90, 300))

    def test_masks_far_from_the_anchor_are_ignored(self):
        near = np.zeros((200, 200), bool)
        near[100:103, 20:120] = True
        far = np.zeros((200, 200), bool)
        far[10:13, 20:120] = True
        kept = masks_near_anchor([near, far], (0, 0), anchor=(70, 100), max_distance=30)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0][:, 1].mean(), 101, delta=0.5)

    def test_entry_ankles_use_topology_indices_and_leg_threshold(self):
        landmarks = [FakeLandmark(0.5, 0.5) for _ in range(COCO_17.num_landmarks)]
        landmarks[15] = FakeLandmark(0.25, 0.9, visibility=0.9)
        landmarks[16] = FakeLandmark(0.75, 0.9, visibility=0.1)
        entry = {"landmarks": landmarks, "bbox": (100, 0, 40, 100), "topology": COCO_17}
        left, right = entry_ankles(entry, threshold=0.3)
        self.assertEqual(left, (110.0, 90.0))
        self.assertIsNone(right)

    def test_observe_returns_lines_and_points_in_source_pixels(self):
        def masks_for(roi):
            mask = np.zeros(roi.shape[:2], np.float32)
            mask[79:82, 10:110] = 1.0  # ski at source y=100 (ROI y=80)
            mask[89:92, 10:110] = 1.0  # ski at source y=110
            return [mask]

        segmenter = FakeSegmenter(masks_for)
        observer = SkiObserver(segmenter, "cpu", None, 0.15)
        frame = np.zeros((300, 400, 3), np.uint8)
        # Box (100, 20, 50, 80): ROI starts at x=60, y=20.
        obs = observer.observe(frame, (100, 20, 50, 80), "1", (120, 92), (120, 104))
        self.assertEqual(segmenter.rois, [(108, 130)])
        self.assertEqual(sorted(line.side for line in obs.lines), ["left", "right"])
        self.assertAlmostEqual(obs.left[1], 100, delta=0.6)
        self.assertAlmostEqual(obs.right[1], 110, delta=0.6)

    def test_no_mask_means_no_points(self):
        observer = SkiObserver(FakeSegmenter(lambda roi: []), "cpu", None, 0.15)
        obs = observer.observe(np.zeros((300, 400, 3), np.uint8), (100, 20, 50, 80), "1",
                               (120, 112), (120, 124))
        self.assertEqual(obs.lines, [])
        self.assertIsNone(obs.left)
        self.assertIsNone(obs.right)


if __name__ == "__main__":
    unittest.main()
