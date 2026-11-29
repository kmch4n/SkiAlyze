"""Still-image flow on CPU with a mocked detector and pose backend.

Specification: docs/spec/image-processing.md (observed behaviour).

Contracts: IMG-01
"""
import unittest

import numpy as np

from src.skisense.pose_topology import COCO_17
from tests.fakes import FakeBackend, PipelineHarness, image_module

SMALL = (10, 10, 20, 40)
LARGE = (80, 20, 50, 90)


class _Landmark:
    def __init__(self, x, y, visibility=1.0):
        self.x, self.y, self.visibility = x, y, visibility


def _analysis():
    keys = ("left_knee", "right_knee", "left_hip", "right_hip",
            "shoulder_tilt", "left_ankle", "right_ankle")
    return {
        "angles": {k: 0.0 for k in keys},
        "evaluations": {k: {"status": "info", "label": "N/A"} for k in keys},
        "score": 0,
    }


def _pose_for(frame, bbox):
    landmarks = [_Landmark(0.5, 0.05 + 0.05 * i) for i in range(COCO_17.num_landmarks)]
    entry = {"landmarks": landmarks, "bbox": tuple(bbox),
             "detection_bbox": tuple(bbox), "topology": COCO_17}
    return entry, _analysis()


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
        return image_module.cv2.imread(str(run_dir / "image_pose.jpg"))

    def test_largest_person_is_analyzed_and_annotated(self):
        backend = FakeBackend(estimate=_pose_for)
        runs = self._run(backend, [SMALL, LARGE])
        self.assertEqual(backend.estimate_calls, [LARGE])
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / "image.jpg").is_file())
        output = self._output(runs[0])
        self.assertIsNotNone(output)
        self.assertGreater(np.abs(output.astype(int) - self.source).max(), 50)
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
        output = self._output(runs[0])
        x, y, w, _h = LARGE
        top_edge = output[y, x + 5:x + w - 5].astype(int)
        self.assertGreater(top_edge[:, 0].mean(), 200, "blue detector bbox expected")
        self.assertLess(np.abs(output[60, 40].astype(int) - 128).max(), 10)

    def test_missing_or_corrupt_input_returns_before_any_output(self):
        (self.harness.input_dir / "broken.jpg").write_bytes(b"not an image")
        for name in ("missing.jpg", "broken.jpg"):
            with self.subTest(name=name):
                backend = FakeBackend(estimate=_pose_for)
                runs = self._run(backend, [LARGE], name=name, write=False)
                self.assertEqual(runs, [])
                self.assertEqual(backend.estimate_calls, [])


if __name__ == "__main__":
    unittest.main()
