"""Still-image flow on CPU with a mocked detector and pose backend.

Specification: docs/spec/image-processing.md (observed behaviour).

Contracts: IMG-01
"""
import unittest

import numpy as np

from src.skialyze.errors import InputError
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, image_module

SMALL = (10, 10, 20, 40)
LARGE = (80, 20, 50, 90)
# Top-left info-panel area for a 160x120 image (draw_info_panel scales by
# width / 1280); it lies outside LARGE, so only the panel can darken it.
PANEL = (slice(2, 30), slice(2, 34))


def _analysis():
    keys = ("left_knee", "right_knee", "left_hip", "right_hip",
            "shoulder_tilt", "left_ankle", "right_ankle")
    return {
        "angles": {k: 0.0 for k in keys},
        "evaluations": {k: {"status": "info", "label": "N/A"} for k in keys},
        "score": 0,
    }


def _pose_for(frame, bbox):
    return coco_pose(bbox, _analysis())


class ProcessImageTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def _run(self, backend, detections, name="skier.png", write=True):
        if write:
            self.source = self.harness.write_image(name)
        with self.harness.image(backend, detections):
            image_module.process_image(image_file=name)
        return self.harness.run_dirs()

    def _output(self, run_dir):
        output = image_module.cv2.imread(str(run_dir / "image_pose.jpg"))
        self.assertIsNotNone(output, "image_pose.jpg expected")
        return output

    def test_largest_person_is_analyzed_and_annotated(self):
        backend = FakeBackend(estimate=_pose_for)
        runs = self._run(backend, [SMALL, LARGE])
        self.assertEqual(backend.estimate_calls, [LARGE])
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / "image.png").is_file())
        output = self._output(runs[0]).astype(int)
        x, y, w, h = LARGE
        interior = output[y + 3:y + h - 3, x + 3:x + w - 3]
        red_excess = interior[..., 2] - np.maximum(interior[..., 0], interior[..., 1])
        self.assertGreater(red_excess.max(), 100, "red joint markers expected inside the bbox")
        self.assertLess(output[PANEL].mean(), 80, "darkened info panel expected")
        self.assertTrue(backend.closed)

    def test_no_person_keeps_the_frame_without_pose(self):
        backend = FakeBackend(estimate=_pose_for)
        runs = self._run(backend, [])
        self.assertEqual(backend.estimate_calls, [])
        output = self._output(runs[0])
        self.assertLess(np.abs(output.astype(int) - self.source).max(), 10)

    def test_pose_failure_keeps_only_the_detector_bbox(self):
        backend = FakeBackend()
        runs = self._run(backend, [LARGE])
        self.assertEqual(backend.estimate_calls, [LARGE])
        output = self._output(runs[0]).astype(int)
        x, y, w, _h = LARGE
        top_band = output[y - 1:y + 2, x + 5:x + w - 5]
        blue_excess = (top_band[..., 0] - top_band[..., 2]).max(axis=0)
        self.assertGreater(blue_excess.mean(), 150, "blue detector bbox expected")
        self.assertLess(np.abs(output[60, 40] - 128).max(), 10)
        self.assertGreater(output[PANEL].mean(), 110, "no info panel without a pose")

    def test_missing_or_corrupt_input_raises_before_any_output(self):
        # Accepted in output-and-failure-semantics.md §3.2 (#24): InputError.
        (self.harness.input_dir / "broken.jpg").write_bytes(b"not an image")
        for name in ("missing.jpg", "broken.jpg"):
            with self.subTest(name=name):
                backend = FakeBackend(estimate=_pose_for)
                with self.assertRaises(InputError):
                    self._run(backend, [LARGE], name=name, write=False)
                self.assertEqual(self.harness.run_dirs(), [])
                self.assertEqual(backend.estimate_calls, [])


if __name__ == "__main__":
    unittest.main()
