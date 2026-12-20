"""SAM3D fast mode is a labelled single-person whole-image mode (#16).

Specification: docs/spec/video-processing.md §5.1 and
docs/spec/pose-backends-and-data-contracts.md §5.1. The backend is built
without loading a model; a fake upstream estimator returns canned outputs.

Contracts: VID-04
"""
import unittest

import numpy as np

from src.skialyze.backends.sam3d_backend import Sam3dBackend
from src.skialyze.backends.yolo11_backend import Yolo11Backend
from src.skialyze.pose_topology import MHR_BODY
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module

WIDTH, HEIGHT = 640, 480

# Consumed MHR joints of an upright skier, in full-frame pixels.
SKELETON = {
    0: (250, 110), 1: (245, 105), 2: (255, 105), 3: (240, 108), 4: (260, 108),
    5: (230, 150), 6: (270, 150), 7: (220, 200), 8: (280, 200),
    9: (235, 250), 10: (265, 250), 11: (232, 320), 12: (268, 320),
    13: (235, 390), 14: (265, 390),
    15: (228, 400), 16: (225, 398), 17: (238, 400),
    18: (272, 400), 19: (275, 398), 20: (262, 400),
    41: (285, 240), 62: (215, 240),
}
# Extent x 215..285, y 105..400 -> 10% margin (7 px, 29.5 px), rounded outward.
SKELETON_BOX = (208, 75, 84, 355)


def _person(dx: float = 0.0, dy: float = 0.0, overrides=None) -> dict:
    """Return one canned upstream output with an image-sized ``bbox``.

    Unused hand-finger slots sit far from the skier, inside the frame, so a
    box built from them would be visibly wrong.
    """
    kp2d = np.full((70, 2), (600.0, 20.0))
    for index, (x, y) in SKELETON.items():
        kp2d[index] = (x + dx, y + dy)
    for index, value in (overrides or {}).items():
        kp2d[index] = value
    kp3d = np.zeros((70, 3))
    kp3d[:, :2] = kp2d / 100.0
    kp3d[:, 2] = 5.0
    return {
        "bbox": np.array([0, 0, WIDTH, HEIGHT], dtype=np.float32),
        "pred_keypoints_2d": kp2d,
        "pred_keypoints_3d": kp3d,
        "pred_vertices": None,
    }


class FakeEstimator:
    """Upstream ``SAM3DBodyEstimator`` stand-in recording its kwargs."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def process_one_image(self, image, **kwargs):
        self.calls.append(kwargs)
        return self.outputs


def _backend(outputs) -> Sam3dBackend:
    """Build ``Sam3dBackend`` without CUDA, weights or ``sam_3d_body``."""
    backend = object.__new__(Sam3dBackend)
    backend._estimator = FakeEstimator(outputs)
    backend._inference_type = "body"
    return backend


def _frame(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    return np.zeros((height, width, 3), np.uint8)


class Sam3dFullFrameBoxTest(unittest.TestCase):

    def test_no_upstream_output_returns_no_entry(self):
        self.assertEqual(_backend([]).estimate_full_frame(_frame()), [])

    def test_upstream_is_called_without_bboxes(self):
        backend = _backend([_person()])
        backend.estimate_full_frame(_frame())
        self.assertEqual(len(backend._estimator.calls), 1)
        self.assertNotIn("bboxes", backend._estimator.calls[0])
        self.assertEqual(backend._estimator.calls[0]["inference_type"], "body")

    def test_box_is_padded_keypoint_extent_not_image_bounds(self):
        results = _backend([_person()]).estimate_full_frame(_frame())
        self.assertEqual(len(results), 1)
        entry, analysis = results[0]
        self.assertEqual(entry["bbox"], SKELETON_BOX)
        self.assertEqual(entry["detection_bbox"], SKELETON_BOX)
        self.assertNotEqual(entry["detection_bbox"], (0, 0, WIDTH, HEIGHT))
        self.assertEqual(entry["bbox_source"], "keypoints")
        self.assertIs(entry["topology"], MHR_BODY)
        self.assertIsNotNone(analysis)

    def test_landmarks_are_normalised_to_the_keypoint_box(self):
        (entry, _), = _backend([_person()]).estimate_full_frame(_frame())
        px, py, pw, ph = entry["bbox"]
        for index, (x, y) in SKELETON.items():
            with self.subTest(index=index):
                self.assertAlmostEqual(entry["landmarks"][index].x, (x - px) / pw)
                self.assertAlmostEqual(entry["landmarks"][index].y, (y - py) / ph)
        # The shoulder center maps back to the same full-frame point.
        cx, cy = video_module.frame_center_from_entry(entry, "shoulder_center")
        self.assertAlmostEqual(cx, 250.0)
        self.assertAlmostEqual(cy, 150.0)

    def test_each_upstream_person_gives_one_entry(self):
        results = _backend([_person(), _person(dx=300)]).estimate_full_frame(_frame())
        boxes = [entry["detection_bbox"] for entry, _ in results]
        x, y, w, h = SKELETON_BOX
        self.assertEqual(boxes, [SKELETON_BOX, (x + 300, y, w, h)])

    def test_nan_and_outside_frame_keypoints_are_ignored(self):
        person = _person(overrides={62: (np.nan, np.nan), 41: (WIDTH + 60, 240),
                                    0: (250, -40), 1: (np.inf, 105)})
        (entry, _), = _backend([person]).estimate_full_frame(_frame())
        # Remaining extent x 220..280, y 105..400 -> margin 6 / 29.5 px.
        self.assertEqual(entry["detection_bbox"], (214, 75, 72, 355))

    def test_fewer_than_two_usable_keypoints_skip_the_person(self):
        nan_all = {index: (np.nan, np.nan) for index in SKELETON}
        one_left = dict(nan_all)
        one_left[5] = SKELETON[5]
        backend = _backend([_person(overrides=nan_all), _person(overrides=one_left)])
        self.assertEqual(backend.estimate_full_frame(_frame()), [])

    def test_missing_keypoints_skip_the_person(self):
        person = _person()
        person["pred_keypoints_2d"] = None
        self.assertEqual(_backend([person]).estimate_full_frame(_frame()), [])


class FullFrameStrategyLabelTest(unittest.TestCase):

    def test_backend_strategy_attributes(self):
        self.assertFalse(Sam3dBackend.full_frame_multi_person)
        self.assertIn("single-person", Sam3dBackend.full_frame_strategy)
        self.assertIn("no person detector", Sam3dBackend.full_frame_strategy)
        self.assertTrue(Yolo11Backend.full_frame_multi_person)
        self.assertIn("multi-person", Yolo11Backend.full_frame_strategy)

    def _run_logs(self, backend, fast_mode=True):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        with harness.video(backend, frame_count=2,
                           draw_info_panel=lambda *_a, **_kw: None):
            video_module.process_video(
                video_file="clip.mp4", fast_mode=fast_mode, target_mode="largest",
            )
        return harness.logs

    @staticmethod
    def _fake(multi_person=None):
        backend = FakeBackend(estimate_full_frame=lambda _frame: [coco_pose(
            (10, 5, 20, 30), {"angles": {}, "evaluations": {}, "score": 70})])
        if multi_person is not None:
            backend.full_frame_strategy = f"strategy multi={multi_person}"
            backend.full_frame_multi_person = multi_person
        return backend

    def test_single_person_backend_logs_strategy_and_one_warning(self):
        logs = self._run_logs(self._fake(multi_person=False))
        self.assertEqual(
            [line for line in logs if "Full-frame strategy" in line],
            ["  - Full-frame strategy: strategy multi=False"],
        )
        # Filter on #16: a developer's .env may add unrelated config warnings.
        warnings = [line for line in logs if "#16" in line]
        self.assertEqual(len(warnings), 1, logs)
        self.assertTrue(warnings[0].startswith("Warning:"))
        self.assertIn("multi-person scenes are unsupported", warnings[0])
        self.assertIn("without --fast", warnings[0])
        self.assertIn("#16", warnings[0])

    def test_multi_person_backend_logs_strategy_without_warning(self):
        logs = self._run_logs(self._fake(multi_person=True))
        self.assertIn("  - Full-frame strategy: strategy multi=True", logs)
        self.assertFalse(any("#16" in line for line in logs), logs)

    def test_backend_without_attributes_logs_unspecified(self):
        logs = self._run_logs(self._fake())
        self.assertIn("  - Full-frame strategy: unspecified", logs)
        self.assertFalse(any("#16" in line for line in logs), logs)

    def test_normal_mode_logs_no_strategy(self):
        logs = self._run_logs(self._fake(multi_person=False), fast_mode=False)
        self.assertFalse(any("Full-frame strategy" in line for line in logs), logs)
        self.assertFalse(any("#16" in line for line in logs), logs)


class Sam3dFastPipelineTest(unittest.TestCase):
    """The keypoint box drives target matching and the drawn bbox."""

    # Large frame: the skier covers about 2.4% of it, so the whole-image box
    # would never pass the IoU >= 0.5 match against a skier-sized plan box.
    BIG_W, BIG_H = 1280, 960

    def _run(self, target_mode, plan=None):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = _backend([_person()])
        drawn, panels = [], []
        overrides = {
            "draw_bbox_on_zoomed_frame": lambda _f, bbox, _z: drawn.append(bbox),
            "draw_info_panel": lambda _f, analysis, **_kw: panels.append(analysis),
        }
        if plan is not None:
            overrides["build_longest_track_plan"] = lambda *_a, **_kw: plan
        with harness.video(backend, frame_count=2, width=self.BIG_W,
                           height=self.BIG_H, **overrides):
            video_module.process_video(
                video_file="clip.mp4", fast_mode=True, target_mode=target_mode,
                video_format="source",
            )
        return drawn, panels

    def test_largest_draws_the_keypoint_box(self):
        drawn, panels = self._run("largest")
        self.assertEqual(drawn, [SKELETON_BOX] * 2)
        self.assertEqual(len(panels), 2)
        self.assertTrue(all(analysis is not None for analysis in panels))

    def test_longest_plan_box_matches_the_keypoint_box(self):
        planned = (210, 100, 80, 310)  # detector-like box around the skier
        plan = video_module.TargetTrackPlan(
            track_id=3, stats=video_module.TrackStats(track_id=3),
            frame_bboxes={1: planned, 2: planned},
        )
        self.assertLessEqual(
            video_module.bbox_iou(planned, (0, 0, self.BIG_W, self.BIG_H)), 0.05)
        drawn, panels = self._run("longest", plan=plan)
        # The matched pose is drawn with its own keypoint box and analyzed.
        self.assertEqual(drawn, [SKELETON_BOX] * 2)
        self.assertEqual(len(panels), 2)
        self.assertTrue(all(analysis is not None for analysis in panels))


if __name__ == "__main__":
    unittest.main()
